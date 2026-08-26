"""
train_segmentation.py — treina um U-Net (encoder ResNet pré-treinado via
segmentation_models_pytorch) para segmentar discos de antibiótico a partir
do dataset gerado por export_disk_masks.py.

Uso:
    python scripts/train_segmentation.py <dataset_dir> --checkpoint disk_seg_best.pt

<dataset_dir> precisa conter:
    images/train/*.png  masks/train/*.png
    images/val/*.png    masks/val/*.png

Requer PyTorch com suporte a CUDA e segmentation-models-pytorch — veja
scripts/requirements-ml.txt.
"""
import argparse
import os
import random

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def letterbox(img, size, pad_value=0):
    """Redimensiona mantendo proporção e preenche até (size, size)."""
    h, w = img.shape[:2]
    scale = size / max(h, w)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(img, (nw, nh), interpolation=interp)
    canvas = np.full((size, size) + img.shape[2:], pad_value, dtype=img.dtype)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top:top + nh, left:left + nw, ...] = resized
    return canvas


def _augment(img, mask):
    if random.random() < 0.5:
        img, mask = np.fliplr(img).copy(), np.fliplr(mask).copy()
    if random.random() < 0.5:
        img, mask = np.flipud(img).copy(), np.flipud(mask).copy()
    k = random.randint(0, 3)
    if k:
        img, mask = np.rot90(img, k).copy(), np.rot90(mask, k).copy()
    if random.random() < 0.5:
        alpha = random.uniform(0.85, 1.15)   # contraste
        beta = random.uniform(-15, 15)       # brilho
        img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    return img, mask


class DiskSegDataset(Dataset):
    def __init__(self, images_dir, masks_dir, img_size, augment=False):
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        self.img_size = img_size
        self.augment = augment
        self.stems = sorted(os.path.splitext(f)[0] for f in os.listdir(images_dir)
                             if f.lower().endswith('.png'))

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, idx):
        stem = self.stems[idx]
        img = cv2.imread(os.path.join(self.images_dir, stem + '.png'))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(os.path.join(self.masks_dir, stem + '.png'), cv2.IMREAD_GRAYSCALE)

        img = letterbox(img, self.img_size)
        mask = letterbox(mask, self.img_size)

        if self.augment:
            img, mask = _augment(img, mask)

        img = img.astype(np.float32) / 255.0
        img = (img - IMAGENET_MEAN) / IMAGENET_STD
        img = np.transpose(img, (2, 0, 1))
        mask = (mask > 127).astype(np.float32)[None, ...]

        return torch.from_numpy(img).float(), torch.from_numpy(mask).float()


def dice_loss(logits, targets, eps=1e-6):
    probs = torch.sigmoid(logits).flatten(1)
    targets = targets.flatten(1)
    inter = (probs * targets).sum(1)
    union = probs.sum(1) + targets.sum(1)
    dice = (2 * inter + eps) / (union + eps)
    return 1 - dice.mean()


def combined_loss(logits, targets):
    return F.binary_cross_entropy_with_logits(logits, targets) + dice_loss(logits, targets)


@torch.no_grad()
def iou_score(logits, targets, thresh=0.5, eps=1e-6):
    preds = (torch.sigmoid(logits) > thresh).float().flatten(1)
    targets = targets.flatten(1)
    inter = (preds * targets).sum(1)
    union = preds.sum(1) + targets.sum(1) - inter
    return ((inter + eps) / (union + eps)).mean().item()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dataset_dir')
    ap.add_argument('--img-size', type=int, default=512)
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--encoder', default='resnet34')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--checkpoint', default='disk_seg_best.pt')
    args = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'device: {device}')

    train_ds = DiskSegDataset(os.path.join(args.dataset_dir, 'images', 'train'),
                               os.path.join(args.dataset_dir, 'masks', 'train'),
                               args.img_size, augment=True)
    val_ds = DiskSegDataset(os.path.join(args.dataset_dir, 'images', 'val'),
                             os.path.join(args.dataset_dir, 'masks', 'val'),
                             args.img_size, augment=False)
    print(f'train: {len(train_ds)} imagens | val: {len(val_ds)} imagens')

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                               num_workers=args.workers, pin_memory=(device == 'cuda'))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.workers, pin_memory=(device == 'cuda'))

    model = smp.Unet(encoder_name=args.encoder, encoder_weights='imagenet',
                      in_channels=3, classes=1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler('cuda', enabled=(device == 'cuda'))

    best_iou = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for imgs, masks in train_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast('cuda', enabled=(device == 'cuda')):
                logits = model(imgs)
                loss = combined_loss(logits, masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item() * imgs.size(0)
        train_loss /= max(1, len(train_ds))
        scheduler.step()

        model.eval()
        val_iou = 0.0
        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs, masks = imgs.to(device), masks.to(device)
                logits = model(imgs)
                val_iou += iou_score(logits, masks) * imgs.size(0)
        val_iou /= max(1, len(val_ds))

        print(f'epoch {epoch:3d}/{args.epochs}  train_loss={train_loss:.4f}  val_iou={val_iou:.4f}')

        if val_iou > best_iou:
            best_iou = val_iou
            torch.save({'model_state': model.state_dict(), 'encoder': args.encoder,
                        'img_size': args.img_size}, args.checkpoint)
            print(f'  -> checkpoint salvo (val_iou={best_iou:.4f})')

    print(f'concluído. melhor val_iou={best_iou:.4f}  checkpoint={args.checkpoint}')


if __name__ == '__main__':
    main()
