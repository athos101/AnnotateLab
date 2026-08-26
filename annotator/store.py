"""
store.py — JSON sidecar I/O for annotations.

Sidecars are the source of truth. Each image ``<stem>.<ext>`` has a sibling
``<stem>.json`` written on every save. The DB holds only a lightweight index.

On-disk sidecar shape (self-describing, one file per image):

    {
      "schema": "annotatelab/1.0",
      "image": "image001.jpg",
      "width": 1600,
      "height": 1200,
      "regions": [
        {"id": "r1", "geometry": "ellipse", "role": "disk", "label": "AMP",
         "source": "manual",
         "ellipse": {"cx": 812, "cy": 640, "rx": 40, "ry": 40, "angle": 0}}
      ]
    }

Views work with a flatter "working" shape where the geometry payload lives
under ``data`` (what the editor sends/consumes):

    {"id": "r1", "geometry": "ellipse", "role": "disk", "label": "AMP",
     "source": "manual", "data": {"cx": .., "cy": .., "rx": .., "ry": .., "angle": 0}}
"""
import os
import json
from pathlib import Path

from .models import HALO_LABEL

SCHEMA_VERSION = 'annotatelab/1.0'
GEOMETRIES = {'ellipse', 'polygon', 'bbox'}


# ── Path safety ──────────────────────────────────────────────────────────
def is_within(base_dir, target_path):
    """True if target_path resolves to a location inside base_dir."""
    if not base_dir:
        return False
    base = os.path.realpath(base_dir)
    target = os.path.realpath(target_path)
    return target == base or target.startswith(base + os.sep)


# ── Role / geometry helpers ──────────────────────────────────────────────
def derive_role(label):
    """Reserved label ``halo`` → 'halo'; anything else → 'disk'."""
    return 'halo' if (label or '').strip().lower() == HALO_LABEL else 'disk'


def region_center(region):
    """(cy, cx) center of a working-shape region, for raster ordering."""
    geom = region.get('geometry')
    d = region.get('data', {})
    if geom == 'ellipse':
        return (d.get('cy', 0), d.get('cx', 0))
    if geom == 'bbox':
        return (d.get('y', 0) + d.get('h', 0) / 2, d.get('x', 0) + d.get('w', 0) / 2)
    if geom == 'polygon':
        pts = d.get('points', [])
        if not pts:
            return (0, 0)
        ys = [p[1] for p in pts]
        xs = [p[0] for p in pts]
        return (sum(ys) / len(ys), sum(xs) / len(xs))
    return (0, 0)


def region_bbox(region):
    """(x0, y0, x1, y1) axis-aligned bounds of a working-shape region."""
    geom = region.get('geometry')
    d = region.get('data', {})
    if geom == 'ellipse':
        cx, cy = d.get('cx', 0), d.get('cy', 0)
        rx, ry = d.get('rx', 0), d.get('ry', 0)
        return (cx - rx, cy - ry, cx + rx, cy + ry)
    if geom == 'bbox':
        x, y = d.get('x', 0), d.get('y', 0)
        return (x, y, x + d.get('w', 0), y + d.get('h', 0))
    if geom == 'polygon':
        pts = d.get('points', [])
        if not pts:
            return (0, 0, 0, 0)
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        return (min(xs), min(ys), max(xs), max(ys))
    return (0, 0, 0, 0)


def sort_regions(regions):
    """Regions in raster order: top-to-bottom, tie-break left-to-right."""
    return sorted(regions, key=region_center)


def image_size(image):
    """(width, height) of the image file on disk (header-only read via PIL)."""
    from PIL import Image as PILImage
    with PILImage.open(image.abs_path) as im:
        return im.size


def match_by_position(regions, layout, width, height):
    """
    Greedy nearest-neighbor match: for each saved layout point
    ``{label, rel_cx, rel_cy}`` (in stored order), assign its label to the
    closest not-yet-used region in ``regions`` (by relative-position
    distance — a fraction of width/height, so it tolerates minor resolution
    differences between the source and target images). Mutates the matched
    regions' ``label``/``role`` in place. Returns the number matched.
    """
    if not regions or not layout or not width or not height:
        return 0
    remaining = list(range(len(regions)))
    centers = []
    for r in regions:
        cy, cx = region_center(r)
        centers.append((cx / width, cy / height))

    matched = 0
    for point in layout:
        if not remaining:
            break
        best_i, best_d2 = None, None
        for i in remaining:
            dx = centers[i][0] - point['rel_cx']
            dy = centers[i][1] - point['rel_cy']
            d2 = dx * dx + dy * dy
            if best_d2 is None or d2 < best_d2:
                best_d2, best_i = d2, i
        regions[best_i]['label'] = point['label']
        regions[best_i]['role'] = derive_role(point['label'])
        remaining.remove(best_i)
        matched += 1
    return matched


# ── Working <-> sidecar conversion ───────────────────────────────────────
def to_sidecar_region(r, index):
    """Normalize a working-shape region into the durable sidecar shape."""
    geom = r.get('geometry') or r.get('shape') or 'bbox'
    if geom not in GEOMETRIES:
        geom = 'bbox'
    label = (r.get('label') or 'object').strip() or 'object'
    data = r.get('data', {}) or {}
    out = {
        'id':       r.get('id') or f'r{index + 1}',
        'geometry': geom,
        'role':     derive_role(label),
        'label':    label,
        'source':   r.get('source', 'manual'),
        geom:       data,
    }
    return out


def from_sidecar_region(r):
    """Convert a durable sidecar region into the working shape for the editor."""
    geom = r.get('geometry', 'bbox')
    return {
        'id':       r.get('id'),
        'geometry': geom,
        'role':     r.get('role', derive_role(r.get('label'))),
        'label':    r.get('label', 'object'),
        'source':   r.get('source', 'manual'),
        'data':     r.get(geom, {}),
    }


# ── Load / save ──────────────────────────────────────────────────────────
def load_regions(image):
    """Return working-shape regions for an image ([] if no sidecar / unreadable)."""
    path = image.sidecar_path
    if not is_within(image.project.source_dir, path) or not os.path.exists(path):
        return []
    try:
        with open(path, 'r', encoding='utf-8') as fh:
            doc = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return []
    return [from_sidecar_region(r) for r in doc.get('regions', [])]


def save_regions(image, regions, width=None, height=None):
    """
    Write the sidecar for an image (full replace) and sync image.annotated.
    ``regions`` are working-shape dicts. Returns the saved working-shape list.
    """
    path = image.sidecar_path
    if not is_within(image.project.source_dir, path):
        raise ValueError('sidecar path escapes project source_dir')

    sidecar_regions = [to_sidecar_region(r, i) for i, r in enumerate(regions)]
    doc = {
        'schema':  SCHEMA_VERSION,
        'image':   image.name,
        'width':   width,
        'height':  height,
        'regions': sidecar_regions,
    }

    if sidecar_regions:
        tmp = path + '.tmp'
        with open(tmp, 'w', encoding='utf-8') as fh:
            json.dump(doc, fh, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
        annotated = True
    else:
        # No regions left: remove the sidecar so the folder stays clean.
        if os.path.exists(path):
            os.remove(path)
        annotated = False

    if image.annotated != annotated:
        image.annotated = annotated
        image.save(update_fields=['annotated'])

    return [from_sidecar_region(r) for r in sidecar_regions]
