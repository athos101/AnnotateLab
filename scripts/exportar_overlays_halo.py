"""
exportar_overlays.py — um PNG por placa de teste, com anotacao, predicao e o
diametro lido de cada disco.

Cada placa e segmentada pelo modelo que NAO a viu no treino (leave-one-group-out),
entao a pasta inteira e material de teste honesto.
"""
import sys, os, json, numpy as np, cv2, torch
sys.path.insert(0, '.')
import train_halo as T
import segmentation_models_pytorch as smp

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
DEST = 'C:/Users/engbi/ComputerVisionProject/halo_seg'
PRED = (195, 229, 0)      # BGR teal
GT = (255, 255, 255)
DISCO = (60, 60, 255)
OK = (120, 220, 120)      # rotulo quando bate
RUIM = (30, 170, 245)     # rotulo quando erra > 2 mm


def discos(g, stem):
    d = json.load(open(f'{T.SRC}/{g}/{stem}.json', encoding='utf-8'))
    return [(r['ellipse']['cx'], r['ellipse']['cy'],
             (r['ellipse']['rx'] + r['ellipse']['ry']) / 2)
            for r in d['regions']
            if r.get('role') == 'disk' and r['geometry'] == 'ellipse']


def gt_mask(g, stem, shape):
    d = json.load(open(f'{T.SRC}/{g}/{stem}.json', encoding='utf-8'))
    m = np.zeros(shape[:2], np.uint8)
    for r in d['regions']:
        if r.get('role') != 'halo':
            continue
        geo = r['geometry']
        e = r[geo]
        if geo == 'ellipse':
            cv2.ellipse(m, (int(e['cx']), int(e['cy'])), (int(e['rx']), int(e['ry'])),
                        e.get('angle', 0), 0, 360, 255, -1)
        elif geo == 'polygon':
            cv2.fillPoly(m, [np.array(e['points'], np.int32)], 255)
    return m


def diametro_radial(mask, cx, cy, n=360):
    """Diametro = 2x a mediana dos raios saindo do centro do disco."""
    h, w = mask.shape
    yi, xi = int(round(cy)), int(round(cx))
    if not (0 <= yi < h and 0 <= xi < w) or mask[yi, xi] <= 127:
        return 0.0
    rs = []
    for k in range(n):
        th = 2 * np.pi * k / n
        ux, uy = np.cos(th), np.sin(th)
        r = 0.0
        while True:
            r += 1.0
            a, b = int(round(cx + ux * r)), int(round(cy + uy * r))
            if not (0 <= a < w and 0 <= b < h) or mask[b, a] <= 127:
                break
        rs.append(r)
    return 2 * float(np.median(rs))


def main():
    os.makedirs(DEST, exist_ok=True)
    resumo = []
    for g in T.GROUPS:
        pasta = os.path.join(DEST, 'overlays', T.NOME_CURTO[g])
        os.makedirs(pasta, exist_ok=True)
        ck = torch.load(f'run/halo_{g}.pt', map_location=dev)
        m = smp.Unet(encoder_name=ck['encoder'], encoder_weights=None, in_channels=3, classes=1)
        m.load_state_dict(ck['model_state'])
        m.to(dev).eval()
        miniaturas = []
        for ip, _ in T.files_of('dataset', g):
            stem = os.path.basename(ip)[:-4][len(g) + 1:]
            img = cv2.imread(ip)
            pred = T.predict(m, img, ck['img_size'], dev)
            gts, pxmm = T.halos_and_scale(g, stem)
            gtm = gt_mask(g, stem, img.shape)
            ds = discos(g, stem)

            out = img.copy()
            veu = out.copy()
            veu[pred > 127] = PRED
            out = cv2.addWeighted(veu, 0.24, out, 0.76, 0)
            cs, _ = cv2.findContours(pred, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, cs, -1, PRED, 2)
            cs, _ = cv2.findContours(gtm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, cs, -1, GT, 2)

            erros = []
            for dx, dy, dr in ds:
                cv2.circle(out, (int(dx), int(dy)), max(2, int(dr * 0.4)), DISCO, -1)
                alvo = next((hd for hx, hy, hd in gts if np.hypot(dx - hx, dy - hy) < hd / 2), None)
                prev = diametro_radial(pred, dx, dy)
                if not pxmm:
                    # Sem disco anotado nao ha escala: rotula em pixels, para a
                    # placa nao virar imagem muda.
                    if alvo is not None and prev > 0:
                        txt = f'{alvo:.0f}/{prev:.0f}px'
                        cor = OK if abs(prev - alvo) / max(alvo, 1) < 0.12 else RUIM
                    elif alvo is None and prev == 0:
                        txt, cor = 'R', OK
                    else:
                        txt, cor = '?', RUIM
                    cv2.putText(out, txt, (int(dx) + 10, int(dy) - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(out, txt, (int(dx) + 10, int(dy) - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.42, cor, 1, cv2.LINE_AA)
                    continue
                if alvo is None and prev == 0:
                    txt = 'R'          # resistente, e o modelo concordou
                    cor = OK
                elif alvo is None:
                    txt = f'R!{prev/pxmm:.0f}'   # sem halo anotado, modelo desenhou
                    cor = RUIM
                elif prev == 0:
                    txt = f'{alvo/pxmm:.0f}/--'  # halo anotado, modelo nao viu
                    cor = RUIM
                else:
                    e = abs(prev - alvo) / pxmm
                    erros.append(e)
                    txt = f'{alvo/pxmm:.0f}/{prev/pxmm:.0f}'
                    cor = OK if e <= 2 else RUIM
                cv2.putText(out, txt, (int(dx) + 10, int(dy) - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(out, txt, (int(dx) + 10, int(dy) - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, cor, 1, cv2.LINE_AA)

            mae = float(np.mean(erros)) if erros else float('nan')
            faixa = np.full((28, out.shape[1], 3), 22, np.uint8)
            # Um halo so vira medida se houver um disco anotado dentro dele: o
            # disco da o centro dos raios e a regua de 6 mm. As placas do grupo C
            # que perderam as deteccoes automaticas de disco caem aqui.
            base = f'{T.NOME_CURTO[g]}/{stem}   {len(gts)} halos'
            if erros:
                rot = f'{base}   MAE {mae:.2f} mm'
                sufixo = f'mae{mae:04.1f}'
            elif not gts:
                rot = f'{T.NOME_CURTO[g]}/{stem}   nenhum halo anotado'
                sufixo = 'sem-halo'
            elif not pxmm:
                rot = f'{base}   SEM DISCO ANOTADO - sem escala, valores em px'
                sufixo = 'discos-faltando'
            else:
                rot = (f'{base}   {len(ds)} discos, nenhum dentro de um halo - '
                       f'nada a parear')
                sufixo = 'discos-faltando'
            cv2.putText(faixa, rot, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.46,
                        (235, 235, 235), 1, cv2.LINE_AA)
            out = np.vstack([faixa, out])

            nome = f'{stem}_{sufixo}.png'
            cv2.imwrite(os.path.join(pasta, nome), out)
            miniaturas.append(cv2.resize(out, (300, int(300 * out.shape[0] / out.shape[1]))))
            resumo.append(dict(grupo=T.NOME_CURTO[g], placa=stem, n_halos=len(gts),
                               mae_mm=None if not erros else mae))

        # folha de contato do grupo
        alt = max(t.shape[0] for t in miniaturas)
        miniaturas = [cv2.copyMakeBorder(t, 0, alt - t.shape[0], 0, 0,
                                         cv2.BORDER_CONSTANT, value=(0, 0, 0)) for t in miniaturas]
        n_reais = len(miniaturas)
        cols = 6
        while len(miniaturas) % cols:
            miniaturas.append(np.zeros_like(miniaturas[0]))
        linhas = [np.hstack(miniaturas[i:i + cols]) for i in range(0, len(miniaturas), cols)]
        cv2.imwrite(os.path.join(DEST, 'overlays', f'_folha_{T.NOME_CURTO[g]}.png'),
                    np.vstack(linhas))
        print(f'{T.NOME_CURTO[g]}: {n_reais} placas -> {pasta}')
        del m
        torch.cuda.empty_cache()

    json.dump(resumo, open(os.path.join(DEST, 'overlays', 'indice.json'), 'w'), indent=1)
    print(f'\n{len(resumo)} placas exportadas em {DEST}/overlays')


if __name__ == '__main__':
    main()
