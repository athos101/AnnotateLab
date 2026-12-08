import os
import io
import re
import sys
import subprocess
import csv
import json
import zipfile
import datetime
import mimetypes

import cv2
import numpy as np

from django.shortcuts import render, redirect, get_object_or_404
from django.http import JsonResponse, HttpResponse, FileResponse, Http404
from django.urls import reverse
from django.views.decorators.http import require_POST, require_GET

from .models import Project, ImageEntry, Tag, TagConfiguration, HALO_LABEL, IMAGE_EXTENSIONS
from . import store
from . import detect as detect_service


DEFAULT_COLORS = [
    '#00e5c3', '#ff6b35', '#4f9dff', '#ffd23f', '#c15cff',
    '#3ddc84', '#ff4f81', '#00bcd4', '#ff9f1c', '#a0e548',
]


# ── helpers ──────────────────────────────────────────────────────────────
def _natural_key(name):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', name)]


def _scan_folder(project):
    """
    (Re)scan project.source_dir for image files, syncing ImageEntry rows in
    place (no copying). Returns the number of images currently indexed.
    """
    src = project.source_dir
    if not src or not os.path.isdir(src):
        return 0

    names = sorted(
        (f for f in os.listdir(src)
         if os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS
         and os.path.isfile(os.path.join(src, f))),
        key=_natural_key,
    )

    existing = {img.name: img for img in project.images.all()}
    seen = set()
    for order, name in enumerate(names):
        seen.add(name)
        img = existing.get(name)
        if img is None:
            img = ImageEntry(project=project, name=name)
        img.order = order
        img.annotated = os.path.exists(img.sidecar_path)
        img.save()

    # Drop rows whose files disappeared from the folder.
    for name, img in existing.items():
        if name not in seen:
            img.delete()

    return len(names)


def _ensure_tag(project, label, color=None):
    """Ensure a Tag row exists for a label; return its color."""
    label = (label or '').strip()
    if not label:
        return DEFAULT_COLORS[0]
    tag, created = Tag.objects.get_or_create(
        project=project, name=label,
        defaults={'color': color or DEFAULT_COLORS[project.tags.count() % len(DEFAULT_COLORS)]},
    )
    if created and color:
        pass  # default already applied
    return tag.color


def _color_map(project):
    return {t.name: t.color for t in project.tags.all()}


def _region_mask(region, x0, y0, cw, ch):
    """uint8 mask (cw x ch) for a region, in crop-local coordinates."""
    mask = np.zeros((ch, cw), np.uint8)
    geom = region.get('geometry')
    d = region.get('data', {})
    if geom == 'ellipse':
        cx = int(round(d.get('cx', 0) - x0)); cy = int(round(d.get('cy', 0) - y0))
        rx = max(1, int(round(d.get('rx', 0)))); ry = max(1, int(round(d.get('ry', 0))))
        cv2.ellipse(mask, (cx, cy), (rx, ry), d.get('angle', 0), 0, 360, 255, -1)
    elif geom == 'polygon':
        pts = np.array([[int(round(p[0] - x0)), int(round(p[1] - y0))]
                        for p in d.get('points', [])], np.int32)
        if len(pts) >= 3:
            cv2.fillPoly(mask, [pts], 255)
    else:  # bbox → full crop
        mask[:] = 255
    return mask


# ── project list / create / delete ───────────────────────────────────────
def index(request):
    projects = Project.objects.all()
    return render(request, 'annotator/index.html', {'projects': projects})


@require_POST
def project_create(request):
    name = request.POST.get('name', '').strip()
    desc = request.POST.get('description', '').strip()
    src  = request.POST.get('source_dir', '').strip()
    if not name:
        return redirect('index')
    p = Project.objects.create(name=name, description=desc, source_dir=src)
    _scan_folder(p)
    return redirect('editor', project_id=p.pk)


@require_POST
def project_delete(request, project_id):
    p = get_object_or_404(Project, pk=project_id)
    p.delete()
    return redirect('index')


@require_POST
def pick_folder(request):
    """Open the OS folder dialog on this machine and return the chosen path."""
    # The window opens on the server's screen, so only the local user may ask.
    if request.META.get('REMOTE_ADDR') not in ('127.0.0.1', '::1'):
        return JsonResponse({'error': 'Seletor disponível apenas neste computador'}, status=403)
    body = json.loads(request.body or '{}')
    initial = (body.get('initial') or '').strip()
    script = os.path.join(os.path.dirname(__file__), 'folder_dialog.py')
    try:
        result = subprocess.run(
            [sys.executable, script, initial],
            capture_output=True, check=True, timeout=300,
        )
    except (OSError, subprocess.SubprocessError):
        return JsonResponse({'error': 'Não foi possível abrir o seletor de pastas'}, status=500)
    return JsonResponse({'path': result.stdout.decode('utf-8')})


@require_POST
def scan_folder(request, project_id):
    """Rescan (or repoint) a project's folder. Body may set a new source_dir."""
    project = get_object_or_404(Project, pk=project_id)
    body = json.loads(request.body or '{}')
    new_src = (body.get('source_dir') or '').strip()
    if new_src:
        project.source_dir = new_src
        project.save(update_fields=['source_dir'])
    if project.source_dir and not os.path.isdir(project.source_dir):
        return JsonResponse({'error': f'Pasta não encontrada: {project.source_dir}'}, status=400)
    count = _scan_folder(project)
    return JsonResponse({'source_dir': project.source_dir, 'images': count})


# ── editor ───────────────────────────────────────────────────────────────
def editor(request, project_id):
    project = get_object_or_404(Project, pk=project_id)
    images = [
        {'id': img.pk, 'name': img.name, 'annotated': img.annotated,
         'url': reverse('image_file', args=[img.pk])}
        for img in project.images.all()
    ]
    tags = list(project.tags.all())
    return render(request, 'annotator/editor.html', {
        'project': project,
        'images_json': json.dumps(images),
        'image_total': len(images),
        'tags': tags,
    })


# ── image file serving ───────────────────────────────────────────────────
@require_GET
def image_file(request, image_id):
    img = get_object_or_404(ImageEntry, pk=image_id)
    path = img.abs_path
    if not store.is_within(img.project.source_dir, path) or not os.path.isfile(path):
        raise Http404('Image not found on disk')
    content_type, _ = mimetypes.guess_type(path)
    return FileResponse(open(path, 'rb'), content_type=content_type or 'application/octet-stream')


# ── image data (regions for one image) ───────────────────────────────────
@require_GET
def image_data(request, image_id):
    img = get_object_or_404(ImageEntry, pk=image_id)
    regions = store.load_regions(img)
    colors = _color_map(img.project)
    for r in regions:
        r['color'] = colors.get(r['label'], DEFAULT_COLORS[0])
    return JsonResponse({
        'id':          img.pk,
        'name':        img.name,
        'url':         reverse('image_file', args=[img.pk]),
        'metadata':    img.metadata,
        'annotations': regions,
    })


# ── save annotations (full replace for one image) ────────────────────────
@require_POST
def save_annotations(request, image_id):
    img  = get_object_or_404(ImageEntry, pk=image_id)
    body = json.loads(request.body)
    regions = body.get('annotations', [])
    width  = body.get('width')
    height = body.get('height')

    # Grow the palette so labels keep stable colors across images.
    for r in regions:
        _ensure_tag(img.project, r.get('label'), r.get('color'))

    saved = store.save_regions(img, regions, width, height)
    colors = _color_map(img.project)
    for r in saved:
        r['color'] = colors.get(r['label'], DEFAULT_COLORS[0])
    return JsonResponse({'saved': saved})


# ── one disk at a clicked point ──────────────────────────────────────────
@require_POST
def disk_at(request, image_id):
    """POST {x, y} in image pixels → {disk: ellipse data | null}. Saves nothing."""
    img = get_object_or_404(ImageEntry, pk=image_id)
    try:
        body = json.loads(request.body)
        found = detect_service.find_disk_at(img.abs_path, float(body['x']), float(body['y']))
    except (KeyError, TypeError, ValueError) as e:
        return JsonResponse({'error': str(e)}, status=400)
    if found is None:
        return JsonResponse({'disk': None})
    cx, cy, r = (round(v, 1) for v in found)
    return JsonResponse({'disk': {'cx': cx, 'cy': cy, 'rx': r, 'ry': r, 'angle': 0.0}})


# ── tag CRUD ─────────────────────────────────────────────────────────────
@require_POST
def tag_create(request, project_id):
    project = get_object_or_404(Project, pk=project_id)
    body    = json.loads(request.body)
    name    = body.get('name', '').strip()
    color   = body.get('color', '#00e5c3')
    if not name:
        return JsonResponse({'error': 'Name required'}, status=400)
    tag, created = Tag.objects.get_or_create(project=project, name=name, defaults={'color': color})
    if not created:
        tag.color = color
        tag.save()
    return JsonResponse({'id': tag.pk, 'name': tag.name, 'color': tag.color})


@require_POST
def tag_delete(request, tag_id):
    tag = get_object_or_404(Tag, pk=tag_id)
    tag.delete()
    return JsonResponse({'deleted': tag_id})


# ── pre-annotation (contour + fitEllipse) ────────────────────────────────
@require_POST
def detect_view(request, project_id):
    """
    POST body:
    {
        "image_ids": [1, 2, 3],     // empty = all images in project
        "label":     "object",       // default label for detections
        "params":    { ...detect params... }
    }
    For each image: drops existing source='auto' regions, keeps manual ones,
    appends fresh detections, writes the sidecar.
    """
    project = get_object_or_404(Project, pk=project_id)
    body    = json.loads(request.body)
    image_ids = body.get('image_ids', [])
    label     = (body.get('label') or 'object').strip() or 'object'
    params    = body.get('params', {})

    _ensure_tag(project, label)

    images = project.images.filter(pk__in=image_ids) if image_ids else project.images.all()

    results, errors = [], []
    for img in images:
        try:
            detected, meta = detect_service.detect(img.abs_path, params, default_label=label)
            existing = [r for r in store.load_regions(img) if r.get('source') != 'auto']
            merged = existing + detected
            store.save_regions(img, merged, meta['width'], meta['height'])
            results.append({'image_id': img.pk, 'image_name': img.name, 'detected': len(detected)})
        except Exception as e:  # noqa: BLE001 — surface per-image failures
            errors.append({'image_id': img.pk, 'error': str(e)})

    return JsonResponse({
        'results': results,
        'errors': errors,
        'total_detected': sum(r['detected'] for r in results),
    })


# ── label sets (ordered label templates) ─────────────────────────────────
@require_GET
def config_list(request, project_id):
    project = get_object_or_404(Project, pk=project_id)
    configs = [
        {'id': c.pk, 'name': c.name, 'tag_names': c.labels, 'count': len(c.layout)}
        for c in project.tag_configs.all()
    ]
    return JsonResponse({'configs': configs})


@require_POST
def config_create(request, project_id):
    """
    POST body: { "name": "grupo 1", "image_id": 12, "width": w, "height": h }
    Captures each region's label plus its position relative to the source
    image (width/height come from the client's already-loaded image; falls
    back to reading the file if omitted).
    """
    project  = get_object_or_404(Project, pk=project_id)
    body     = json.loads(request.body)
    name     = body.get('name', '').strip()
    image_id = body.get('image_id')
    if not name:
        return JsonResponse({'error': 'Nome obrigatório'}, status=400)

    image   = get_object_or_404(ImageEntry, pk=image_id, project=project)
    regions = store.load_regions(image)
    if not regions:
        return JsonResponse({'error': 'Nenhuma região nesta imagem.'}, status=400)

    width, height = body.get('width'), body.get('height')
    if not width or not height:
        width, height = store.image_size(image)

    layout = []
    for r in regions:
        cy, cx = store.region_center(r)
        layout.append({'label': r['label'], 'rel_cx': cx / width, 'rel_cy': cy / height})

    config, created = TagConfiguration.objects.update_or_create(
        project=project, name=name, defaults={'layout': layout},
    )
    return JsonResponse({'id': config.pk, 'name': config.name,
                         'tag_names': config.labels, 'created': created})


@require_POST
def config_apply(request, project_id, config_id):
    """
    POST body: { "image_ids": [1, 2] }  // empty = all project images
    For each image, matches each saved layout point to the nearest region
    there (by relative position) and assigns its label — not by draw/
    detection order, which can vary between images.
    """
    project = get_object_or_404(Project, pk=project_id)
    config  = get_object_or_404(TagConfiguration, pk=config_id, project=project)
    body    = json.loads(request.body)
    image_ids = body.get('image_ids', [])

    for lbl in config.labels:
        _ensure_tag(project, lbl)

    images = project.images.filter(pk__in=image_ids) if image_ids else project.images.all()

    results = []
    for image in images:
        regions = store.load_regions(image)
        if not regions:
            results.append({'image_id': image.pk, 'image_name': image.name,
                            'applied': 0, 'detected': 0,
                            'expected': len(config.layout), 'status': 'no_regions'})
            continue

        width, height = store.image_size(image)
        matched = store.match_by_position(regions, config.layout, width, height)
        store.save_regions(image, regions)

        status = 'ok' if matched == len(regions) == len(config.layout) else 'count_mismatch'
        results.append({'image_id': image.pk, 'image_name': image.name,
                        'applied': matched, 'detected': len(regions),
                        'expected': len(config.layout), 'status': status})

    return JsonResponse({'config': config.name, 'results': results,
                         'total_applied': sum(r['applied'] for r in results)})


@require_POST
def config_delete(request, config_id):
    config = get_object_or_404(TagConfiguration, pk=config_id)
    config.delete()
    return JsonResponse({'deleted': config_id})


# ── exports ──────────────────────────────────────────────────────────────
@require_GET
def export_json(request, project_id):
    """Aggregate all sidecars into one downloadable JSON."""
    project = get_object_or_404(Project, pk=project_id)
    payload = {
        'version':     store.SCHEMA_VERSION,
        'exported_at': datetime.datetime.utcnow().isoformat() + 'Z',
        'project':     project.name,
        'source_dir':  project.source_dir,
        'images': [],
    }
    for img in project.images.all():
        payload['images'].append({
            'id':          img.pk,
            'filename':    img.name,
            'metadata':    img.metadata,
            'regions':     store.load_regions(img),
        })
    response = HttpResponse(json.dumps(payload, indent=2, ensure_ascii=False),
                            content_type='application/json')
    fname = f"annotations_{re.sub(r'[^-\\w.]', '_', project.name)}.json"
    response['Content-Disposition'] = f'attachment; filename="{fname}"'
    return response


def _safe_name(s):
    return re.sub(r'[^\w\-.]', '_', s)


@require_POST
def export_subset(request, project_id):
    """
    POST body: { "labels": ["AMP", "GEN"] } or { "tag_ids": [...] }
    Crops every region with a selected label from every image into a ZIP with
    per-label folders + manifest.csv. For the disk classifier dataset.
    """
    project = get_object_or_404(Project, pk=project_id)
    body    = json.loads(request.body)

    labels = set(body.get('labels', []))
    if not labels and body.get('tag_ids'):
        labels = set(Tag.objects.filter(project=project, pk__in=body['tag_ids'])
                     .values_list('name', flat=True))
    if not labels:
        return JsonResponse({'error': 'Selecione ao menos um rótulo'}, status=400)

    buffer = io.BytesIO()
    counts = {}
    manifest_rows = []

    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as zf:
        for img in project.images.all():
            regions = [r for r in store.load_regions(img) if r['label'] in labels]
            if not regions:
                continue
            bgr = cv2.imread(img.abs_path)
            if bgr is None:
                continue
            H, W = bgr.shape[:2]
            stem = _safe_name(os.path.splitext(img.name)[0])

            for idx, r in enumerate(regions):
                x0, y0, x1, y1 = store.region_bbox(r)
                x0, y0 = max(0, int(x0)), max(0, int(y0))
                x1, y1 = min(W, int(x1)), min(H, int(y1))
                if x1 - x0 < 2 or y1 - y0 < 2:
                    continue
                crop = bgr[y0:y1, x0:x1].copy()
                if r['geometry'] in ('ellipse', 'polygon'):
                    mask = _region_mask(r, x0, y0, x1 - x0, y1 - y0)
                    crop[mask == 0] = 0

                folder = _safe_name(r['label'])
                fname = f'{stem}_r{idx}.png'
                ok, enc = cv2.imencode('.png', crop)
                if not ok:
                    continue
                zf.writestr(f'{folder}/{fname}', enc.tobytes())
                counts[r['label']] = counts.get(r['label'], 0) + 1
                manifest_rows.append([f'{folder}/{fname}', r['label'], img.name,
                                      r['geometry'], r['role']])

        manifest = io.StringIO()
        writer = csv.writer(manifest)
        writer.writerow(['filename', 'class', 'source_image', 'geometry', 'role'])
        writer.writerows(manifest_rows)
        zf.writestr('manifest.csv', manifest.getvalue())

    buffer.seek(0)
    response = HttpResponse(buffer.read(), content_type='application/zip')
    response['Content-Disposition'] = f'attachment; filename="subset_{_safe_name(project.name)}.zip"'
    response['X-Subset-Counts'] = json.dumps(counts)
    return response


@require_POST
def export_masks(request, project_id):
    """
    POST body: { "image_ids": [...] }  // empty = all
    For each image with halo regions, rasterizes them into a single-channel PNG
    mask (halo pixels = 255) for the segmentation dataset.
    """
    project = get_object_or_404(Project, pk=project_id)
    body    = json.loads(request.body or '{}')
    image_ids = body.get('image_ids', [])
    images = project.images.filter(pk__in=image_ids) if image_ids else project.images.all()

    buffer = io.BytesIO()
    made = 0
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as zf:
        for img in images:
            halos = [r for r in store.load_regions(img)
                     if r['label'].strip().lower() == HALO_LABEL]
            if not halos:
                continue
            probe = cv2.imread(img.abs_path)
            if probe is None:
                continue
            H, W = probe.shape[:2]
            mask = np.zeros((H, W), np.uint8)
            for r in halos:
                geom, d = r['geometry'], r['data']
                if geom == 'ellipse':
                    cv2.ellipse(mask, (int(d['cx']), int(d['cy'])),
                                (max(1, int(d['rx'])), max(1, int(d['ry']))),
                                d.get('angle', 0), 0, 360, 255, -1)
                elif geom == 'polygon':
                    pts = np.array([[int(p[0]), int(p[1])] for p in d.get('points', [])], np.int32)
                    if len(pts) >= 3:
                        cv2.fillPoly(mask, [pts], 255)
                elif geom == 'bbox':
                    cv2.rectangle(mask, (int(d['x']), int(d['y'])),
                                  (int(d['x'] + d['w']), int(d['y'] + d['h'])), 255, -1)
            ok, enc = cv2.imencode('.png', mask)
            if not ok:
                continue
            zf.writestr(f'{_safe_name(os.path.splitext(img.name)[0])}_mask.png', enc.tobytes())
            made += 1

    buffer.seek(0)
    response = HttpResponse(buffer.read(), content_type='application/zip')
    response['Content-Disposition'] = f'attachment; filename="masks_{_safe_name(project.name)}.zip"'
    response['X-Mask-Count'] = str(made)
    return response
