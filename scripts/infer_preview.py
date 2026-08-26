"""
infer_preview.py — roda um checkpoint treinado de segmentação de discos em
algumas imagens e salva overlays visuais (círculos previstos em verde), para
você conferir se o modelo resolve melhor o caso do disco na frente da fita
do que o contorno+fitEllipse atual.

O segundo argumento pode ser uma pasta de imagens OU uma imagem avulsa.

Uso:
    python scripts/infer_preview.py <checkpoint.pt> <images_dir|imagem.jpg> <output_dir> [--limit 20] [--min-area 150]
"""
import argparse
import os

import cv2
import numpy as np
import torch
import segmentation_models_pytorch as smp

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}


def letterbox(img, size, pad_value=0):
    h, w = img.shape[:2]
    scale = size / max(h, w)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(img, (nw, nh), interpolation=interp)
    canvas = np.full((size, size) + img.shape[2:], pad_value, dtype=img.dtype)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top:top + nh, left:left + nw, ...] = resized
    return canvas, scale, top, left


def load_model(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location=device)
    model = smp.Unet(encoder_name=ckpt['encoder'], encoder_weights=None, in_channels=3, classes=1)
    model.load_state_dict(ckpt['model_state'])
    model.to(device).eval()
    return model, ckpt['img_size']


@torch.no_grad()
def predict_mask(model, img, img_size, device):
    h, w = img.shape[:2]
    canvas, scale, top, left = letterbox(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), img_size)
    x = canvas.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    x = np.transpose(x, (2, 0, 1))[None, ...]
    x = torch.from_numpy(x).float().to(device)
    logits = model(x)
    prob = torch.sigmoid(logits)[0, 0].cpu().numpy()
    pred = (prob > 0.5).astype(np.uint8) * 255

    nh, nw = int(round(h * scale)), int(round(w * scale))
    pred = pred[top:top + nh, left:left + nw]
    pred = cv2.resize(pred, (w, h), interpolation=cv2.INTER_NEAREST)
    return pred


def circles_from_mask(mask, min_area=150):
    """Componentes conectados -> (cx, cy, r, circularidade) via minEnclosingCircle."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    circles = []
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < min_area:
            continue
        comp = (labels == i).astype(np.uint8) * 255
        contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        cnt = max(contours, key=cv2.contourArea)
        (cx, cy), r = cv2.minEnclosingCircle(cnt)
        circularity = area / (np.pi * r * r) if r > 0 else 0
        circles.append((cx, cy, r, circularity))
    return circles


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('checkpoint')
    ap.add_argument('images', metavar='images_dir', help='pasta de imagens ou uma imagem avulsa')
    ap.add_argument('output_dir')
    ap.add_argument('--limit', type=int, default=20)
    ap.add_argument('--min-area', type=int, default=150)
    args = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, img_size = load_model(args.checkpoint, device)
    os.makedirs(args.output_dir, exist_ok=True)

    if os.path.isdir(args.images):
        images_dir = args.images
        names = sorted(f for f in os.listdir(images_dir)
                       if os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS)[:args.limit]
    else:
        images_dir, name = os.path.split(args.images)
        names = [name]

    for name in names:
        img = cv2.imread(os.path.join(images_dir, name))
        if img is None:
            continue
        mask = predict_mask(model, img, img_size, device)
        circles = circles_from_mask(mask, args.min_area)

        overlay = img.copy()
        for cx, cy, r, circularity in circles:
            color = (0, 255, 0) if circularity > 0.7 else (0, 165, 255)  # laranja = forma suspeita
            cv2.circle(overlay, (int(cx), int(cy)), int(r), color, 2)
            cv2.circle(overlay, (int(cx), int(cy)), 2, color, -1)
        blended = cv2.addWeighted(overlay, 0.85, img, 0.15, 0)

        stem = os.path.splitext(name)[0]
        cv2.imwrite(os.path.join(args.output_dir, f'{stem}_overlay.png'), blended)
        cv2.imwrite(os.path.join(args.output_dir, f'{stem}_mask.png'), mask)
        print(f'{name}: {len(circles)} discos detectados')

    print(f'overlays salvos em {args.output_dir}')


if __name__ == '__main__':
    main()
