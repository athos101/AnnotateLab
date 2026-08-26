"""
export_disk_masks.py — monta um dataset imagem/máscara para segmentação a
partir dos sidecars do AnnotateLab. Use --role para escolher o alvo: os discos
de antibiótico (padrão) ou os halos de inibição.

Toda região com role == "disk" (ou seja, qualquer rótulo que não seja
"halo" — AMP, GEN, CIP, ...) é rasterizada numa única máscara binária por
imagem (disco = 255, fundo = 0). A identidade do antibiótico é descartada de
propósito: o modelo só aprende "este pixel é disco", não qual antibiótico é.

Uso:
    python scripts/export_disk_masks.py <source_dir> [<source_dir> ...] <output_dir> [opções]

Cada <source_dir> é a pasta vinculada de um projeto do AnnotateLab (imagens +
sidecars *.json lado a lado). O nome da pasta vira o *grupo* — um modelo de
placa / lote de aquisição. Como os nomes de arquivo costumam ser só números e
colidem entre pastas, a saída é sempre prefixada com o grupo.

Dois layouts de saída:

  --layout group  (padrão)   images/<grupo>/*.png   masks/<grupo>/*.png
      Preserva o grupo. É o layout exigido pelo train_segmentation.py, que faz
      leave-one-group-out: treina em N-1 grupos e testa no grupo deixado de
      fora, medindo generalização para um modelo de placa nunca visto.

  --layout split              images/train/*.png     masks/train/*.png
                              images/val/*.png       masks/val/*.png
      Split aleatório ignorando o grupo. Só serve pra sanity check — mistura
      placas do mesmo lote entre treino e validação e infla a métrica.
"""
import argparse
import json
import os
import random
import sys

import cv2
import numpy as np

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}


def find_pairs(source_dir):
    """Gera (image_path, sidecar_path, group, stem) para cada imagem com sidecar."""
    group = os.path.basename(os.path.normpath(source_dir))
    for name in sorted(os.listdir(source_dir)):
        stem, ext = os.path.splitext(name)
        if ext.lower() not in IMAGE_EXTENSIONS:
            continue
        sidecar_path = os.path.join(source_dir, stem + '.json')
        if os.path.isfile(sidecar_path):
            yield os.path.join(source_dir, name), sidecar_path, group, stem


def rasterize(sidecar, width, height, role='disk'):
    """Máscara binária (uint8, objeto=255) de toda região com este ``role``."""
    mask = np.zeros((height, width), np.uint8)
    for r in sidecar.get('regions', []):
        if r.get('role') != role:
            continue
        geom = r.get('geometry')
        d = r.get(geom, {}) or {}
        if geom == 'ellipse':
            cx, cy = int(round(d.get('cx', 0))), int(round(d.get('cy', 0)))
            rx = max(1, int(round(d.get('rx', 0))))
            ry = max(1, int(round(d.get('ry', 0))))
            cv2.ellipse(mask, (cx, cy), (rx, ry), d.get('angle', 0), 0, 360, 255, -1)
        elif geom == 'polygon':
            pts = np.array([[int(round(p[0])), int(round(p[1]))]
                            for p in d.get('points', [])], np.int32)
            if len(pts) >= 3:
                cv2.fillPoly(mask, [pts], 255)
        elif geom == 'bbox':
            x0, y0 = int(round(d.get('x', 0))), int(round(d.get('y', 0)))
            x1, y1 = int(round(x0 + d.get('w', 0))), int(round(y0 + d.get('h', 0)))
            cv2.rectangle(mask, (x0, y0), (x1, y1), 255, -1)
    return mask


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('paths', nargs='+',
                    help='uma ou mais pastas de projeto, seguidas da pasta de saída (último argumento)')
    ap.add_argument('--layout', choices=('group', 'split'), default='group',
                    help='"group" (padrão) preserva o grupo; "split" faz train/val aleatório')
    ap.add_argument('--val-split', type=float, default=0.1,
                    help='apenas com --layout split: fração reservada para validação')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--role', choices=('disk', 'halo'), default='disk',
                    help='qual role rasterizar na máscara (padrão: disk)')
    ap.add_argument('--min-disks', type=int, default=1,
                    dest='min_objects',
                    help='pula imagens com menos que este número de objetos do --role (padrão 1)')
    ap.add_argument('--max-side', type=int, default=0,
                    help='se >0, reduz a imagem (e a máscara) para no máximo este lado maior')
    args = ap.parse_args()

    if len(args.paths) < 2:
        sys.exit('Informe pelo menos uma source_dir e a output_dir.')
    *source_dirs, output_dir = args.paths

    pairs = []
    for source_dir in source_dirs:
        found = list(find_pairs(source_dir))
        print(f'{source_dir}: {len(found)} pares imagem+sidecar')
        pairs.extend(found)
    if not pairs:
        sys.exit('Nenhum par imagem+sidecar encontrado.')

    random.Random(args.seed).shuffle(pairs)
    n_val = max(1, int(len(pairs) * args.val_split)) if args.layout == 'split' else 0

    made = {}
    disks = {}
    skipped = 0
    for i, (img_path, sidecar_path, group, stem) in enumerate(pairs):
        bucket = group if args.layout == 'group' else ('val' if i < n_val else 'train')
        with open(sidecar_path, 'r', encoding='utf-8') as fh:
            sidecar = json.load(fh)

        n_objs = sum(1 for r in sidecar.get('regions', []) if r.get('role') == args.role)
        if n_objs < args.min_objects:
            skipped += 1
            continue

        img = cv2.imread(img_path)
        if img is None:
            print(f'pulando (ilegível): {img_path}')
            skipped += 1
            continue
        h, w = img.shape[:2]
        mask = rasterize(sidecar, w, h, args.role)

        if args.max_side and max(h, w) > args.max_side:
            scale = args.max_side / max(h, w)
            nw, nh = int(round(w * scale)), int(round(h * scale))
            img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
            mask = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)

        img_out_dir = os.path.join(output_dir, 'images', bucket)
        mask_out_dir = os.path.join(output_dir, 'masks', bucket)
        os.makedirs(img_out_dir, exist_ok=True)
        os.makedirs(mask_out_dir, exist_ok=True)
        out_name = f'{group}_{stem}.png'
        cv2.imwrite(os.path.join(img_out_dir, out_name), img)
        cv2.imwrite(os.path.join(mask_out_dir, out_name), mask)
        made[bucket] = made.get(bucket, 0) + 1
        disks[bucket] = disks.get(bucket, 0) + n_objs

    print(f'Dataset escrito em {output_dir}  (layout={args.layout})')
    for bucket in sorted(made):
        n = made[bucket]
        print(f'  {bucket:>10}: {n:5d} imagens | {disks[bucket]:6d} {args.role}s | {disks[bucket]/n:.1f} {args.role}s/imagem')
    if skipped:
        print(f'  ignorados: {skipped} (sem disco anotado ou imagem ilegível)')


if __name__ == '__main__':
    main()
