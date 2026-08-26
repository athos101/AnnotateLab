"""
train_halo.py — U-Net para segmentar halos de inibicao, com leave-one-group-out.

Cada grupo e testado por um modelo que nunca viu nenhuma placa dele. A metrica
que importa nao e IoU de pixel e sim o **erro de diametro em mm**, porque e o
diametro que vira S/I/R. A escala vem dos discos anotados da propria placa
(disco = 6 mm por norma CLSI/EUCAST), nao de uma constante global.
"""
import argparse, glob, json, os, random, time
import cv2, numpy as np, torch, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD  = np.array([0.229, 0.224, 0.225], np.float32)
DISC_MM = 6.0
GROUPS = ['C_red', 'NF_red', 'TH_red', 'TU1_red']
NOME_CURTO = {'C_red': 'C', 'NF_red': 'NF', 'TH_red': 'TH', 'TU1_red': 'TU1'}
SRC = 'C:/Users/engbi/ComputerVisionProject/annotatelab_export'


def letterbox(img, size, pad=0):
    h, w = img.shape[:2]
    s = size / max(h, w)
    nh, nw = max(1, int(round(h * s))), max(1, int(round(w * s)))
    r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    c = np.full((size, size) + img.shape[2:], pad, img.dtype)
    t, l = (size - nh) // 2, (size - nw) // 2
    c[t:t + nh, l:l + nw, ...] = r
    return c, s, t, l


def augment(img, mask):
    if random.random() < 0.5:
        img, mask = np.fliplr(img).copy(), np.fliplr(mask).copy()
    if random.random() < 0.5:
        img, mask = np.flipud(img).copy(), np.flipud(mask).copy()
    k = random.randint(0, 3)
    if k:
        img, mask = np.rot90(img, k).copy(), np.rot90(mask, k).copy()
    if random.random() < 0.7:
        # A escala varia entre placas; o zoom ensina o modelo a nao decorar tamanho.
        z = random.uniform(0.75, 1.35)
        h, w = img.shape[:2]
        nh, nw = int(h * z), int(w * z)
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
    if random.random() < 0.6:
        img = np.clip(img.astype(np.float32) * random.uniform(0.75, 1.3)
                      + random.uniform(-25, 25), 0, 255).astype(np.uint8)
    if random.random() < 0.3:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.int16)
        hsv[..., 0] = (hsv[..., 0] + random.randint(-15, 15)) % 180
        img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    return img, mask


class HaloDS(Dataset):
    def __init__(self, files, size, aug):
        self.files, self.size, self.aug = files, size, aug

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        ip, mp = self.files[i]
        img = cv2.imread(ip)
        mask = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
        if self.aug:
            img, mask = augment(img, mask)
        img, _, _, _ = letterbox(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), self.size)
        mask, _, _, _ = letterbox(mask, self.size)
        x = ((img.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)
        y = (mask > 127).astype(np.float32)[None]
        return torch.from_numpy(x), torch.from_numpy(y)


def loss_fn(logits, y):
    bce = F.binary_cross_entropy_with_logits(logits, y)
    p = torch.sigmoid(logits)
    inter = (p * y).sum((1, 2, 3))
    den = p.sum((1, 2, 3)) + y.sum((1, 2, 3))
    dice = 1 - ((2 * inter + 1) / (den + 1)).mean()
    return bce + dice


def iou_of(logits, y):
    p = (torch.sigmoid(logits) > 0.5).float()
    i = (p * y).sum((1, 2, 3))
    u = ((p + y) > 0).float().sum((1, 2, 3))
    return ((i + 1e-6) / (u + 1e-6)).mean().item()


def halos_and_scale(group, stem):
    """[(cx, cy, diam_px)] dos halos + px por mm derivado dos discos da placa."""
    d = json.load(open(f'{SRC}/{group}/{stem}.json', encoding='utf-8'))
    discs = [r for r in d['regions'] if r.get('role') == 'disk' and r['geometry'] == 'ellipse']
    pxmm = None
    if discs:
        rr = np.median([(r['ellipse']['rx'] + r['ellipse']['ry']) / 2 for r in discs])
        pxmm = rr / (DISC_MM / 2)
    out = []
    for r in d['regions']:
        if r.get('role') != 'halo':
            continue
        g = r['geometry']
        e = r.get(g, {})
        if g == 'ellipse':
            a = np.pi * e['rx'] * e['ry']
            cx, cy = e['cx'], e['cy']
        elif g == 'polygon':
            q = np.array(e['points'], float)
            a = abs(np.dot(q[:, 0], np.roll(q[:, 1], -1)) - np.dot(q[:, 1], np.roll(q[:, 0], -1))) / 2
            cx, cy = q[:, 0].mean(), q[:, 1].mean()
        else:
            a = e.get('w', 0) * e.get('h', 0)
            cx, cy = e.get('x', 0) + e.get('w', 0) / 2, e.get('y', 0) + e.get('h', 0) / 2
        out.append((cx, cy, 2 * np.sqrt(a / np.pi)))
    return out, pxmm


@torch.no_grad()
def predict(model, img, size, dev):
    h, w = img.shape[:2]
    cv_, s, t, l = letterbox(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), size)
    x = ((cv_.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None]
    p = torch.sigmoid(model(torch.from_numpy(x).float().to(dev)))[0, 0].cpu().numpy()
    p = (p > 0.5).astype(np.uint8) * 255
    nh, nw = int(round(h * s)), int(round(w * s))
    return cv2.resize(p[t:t + nh, l:l + nw], (w, h), interpolation=cv2.INTER_NEAREST)


def evaluate(model, files, size, dev):
    tp = fp = fn = 0
    derr, cerr, ious, per_img = [], [], [], []
    for ip, mp in files:
        base = os.path.basename(ip)[:-4]
        group = next(g for g in GROUPS if base.startswith(g + '_'))
        stem = base[len(group) + 1:]
        img = cv2.imread(ip)
        gt_mask = cv2.imread(mp, cv2.IMREAD_GRAYSCALE) > 127
        pred = predict(model, img, size, dev)
        pb = pred > 127
        inter = (pb & gt_mask).sum()
        uni = (pb | gt_mask).sum()
        iou = inter / uni if uni else 1.0
        ious.append(iou)

        gts, pxmm = halos_and_scale(group, stem)
        n, lab, stt, cen = cv2.connectedComponentsWithStats(pred, connectivity=8)
        preds = []
        for i in range(1, n):
            a = stt[i, cv2.CC_STAT_AREA]
            if a < 200:
                continue
            preds.append((cen[i][0], cen[i][1], 2 * np.sqrt(a / np.pi)))

        used = set()
        img_tp = 0
        img_derr = []
        for pcx, pcy, pd in preds:
            hit, best = None, 1e9
            for k, (gcx, gcy, gd) in enumerate(gts):
                if k in used:
                    continue
                dist = np.hypot(pcx - gcx, pcy - gcy)
                if dist < gd / 2 and dist < best:
                    best, hit = dist, k
            if hit is None:
                fp += 1
            else:
                used.add(hit)
                tp += 1
                img_tp += 1
                gd = gts[hit][2]
                if pxmm:
                    e_mm = abs(pd - gd) / pxmm
                    derr.append(e_mm)
                    img_derr.append(e_mm)
                cerr.append(best)
        fn += len(gts) - len(used)
        per_img.append(dict(group=group, stem=stem, iou=float(iou), n_gt=len(gts),
                            n_pred=len(preds), tp=img_tp,
                            diam_mae_mm=float(np.mean(img_derr)) if img_derr else None,
                            px_per_mm=float(pxmm) if pxmm else None))

    P = tp / max(tp + fp, 1)
    R = tp / max(tp + fn, 1)
    return dict(pixel_iou=float(np.mean(ious)), precision=P, recall=R,
                f1=2 * P * R / max(P + R, 1e-9), tp=tp, fp=fp, fn=fn,
                diam_mae_mm=float(np.mean(derr)) if derr else None,
                diam_median_mm=float(np.median(derr)) if derr else None,
                diam_p95_mm=float(np.percentile(derr, 95)) if derr else None,
                diam_within_2mm=float(np.mean([e <= 2.0 for e in derr])) if derr else None,
                diam_within_3mm=float(np.mean([e <= 3.0 for e in derr])) if derr else None,
                center_err_px=float(np.median(cerr)) if cerr else None,
                n_diam=len(derr), diam_errors=[float(e) for e in derr],
                per_image=per_img)


def files_of(ds, group):
    out = []
    for ip in sorted(glob.glob(os.path.join(ds, 'images', group, '*.png'))):
        mp = ip.replace(os.sep + 'images' + os.sep, os.sep + 'masks' + os.sep)
        out.append((ip, mp))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset')
    ap.add_argument('--out', required=True)
    ap.add_argument('--img-size', type=int, default=512)
    ap.add_argument('--epochs', type=int, default=45)
    ap.add_argument('--batch-size', type=int, default=4)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--encoder', default='resnet34')
    a = ap.parse_args()

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    os.makedirs(a.out, exist_ok=True)
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    print(f'device={dev}', flush=True)

    resultados = {}
    for holdout in GROUPS:
        t0 = time.time()
        tr = []
        for g in GROUPS:
            if g != holdout:
                tr.extend(files_of(a.dataset, g))
        random.Random(0).shuffle(tr)
        nval = max(4, int(len(tr) * 0.12))
        val, tr = tr[:nval], tr[nval:]
        te = files_of(a.dataset, holdout)
        print(f'\n===== holdout {holdout} | train={len(tr)} val={len(val)} test={len(te)} =====', flush=True)

        model = smp.Unet(encoder_name=a.encoder, encoder_weights='imagenet',
                         in_channels=3, classes=1).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
        scaler = torch.amp.GradScaler('cuda', enabled=(dev == 'cuda'))
        dl = DataLoader(HaloDS(tr, a.img_size, True), batch_size=a.batch_size, shuffle=True, num_workers=0)
        vl = DataLoader(HaloDS(val, a.img_size, False), batch_size=a.batch_size, shuffle=False, num_workers=0)

        best = 0.0
        hist = []
        ck = os.path.join(a.out, f'halo_{holdout}.pt')
        for ep in range(1, a.epochs + 1):
            model.train()
            tot = 0.0
            for x, y in dl:
                x, y = x.to(dev), y.to(dev)
                opt.zero_grad()
                with torch.amp.autocast('cuda', enabled=(dev == 'cuda')):
                    l = loss_fn(model(x), y)
                scaler.scale(l).backward()
                scaler.step(opt)
                scaler.update()
                tot += l.item() * x.size(0)
            sch.step()
            model.eval()
            vi = 0.0
            with torch.no_grad():
                for x, y in vl:
                    vi += iou_of(model(x.to(dev)), y.to(dev)) * x.size(0)
            vi /= max(1, len(val))
            tot /= max(1, len(tr))
            hist.append(dict(epoch=ep, train_loss=tot, val_iou=vi))
            if vi > best:
                best = vi
                torch.save({'model_state': model.state_dict(), 'encoder': a.encoder,
                            'img_size': a.img_size}, ck)
            if ep % 5 == 0 or ep == 1:
                print(f'  ep {ep:3d}/{a.epochs} loss={tot:.4f} val_iou={vi:.4f}', flush=True)

        model.load_state_dict(torch.load(ck, map_location=dev)['model_state'])
        model.eval()
        m = evaluate(model, te, a.img_size, dev)
        m.update(best_val_iou=best, history=hist, n_train=len(tr), n_val=len(val),
                 n_test=len(te), minutes=(time.time() - t0) / 60)
        resultados[holdout] = m
        print(f'  -> TESTE {holdout}: IoU={m["pixel_iou"]:.4f} F1={m["f1"]:.4f} '
              f'MAE diam={m["diam_mae_mm"]:.2f}mm ({m["minutes"]:.1f} min)', flush=True)
        json.dump(resultados, open(os.path.join(a.out, 'resultados.json'), 'w'), indent=2)
    print('\nCONCLUIDO')


if __name__ == '__main__':
    main()
