"""
medir_halos.py — converte a máscara de halos em um diâmetro por disco.

Halos que se tocam formam um único componente conectado, e isso está correto:
duas zonas encostadas *são* uma região contígua de inibição. Medir o componente,
porém, mede a mancha inteira. A norma (CLSI/EUCAST) manda medir o raio no lado
desimpedido e dobrar — e como o centro de cada disco é conhecido, dá para fazer
isso literalmente.

A fusão só pode **esticar** um raio, nunca encurtá-lo. Como a mediana só quebra
quando mais da metade das direções está contaminada, e a fração bloqueada mais
alta observada em 756 discos foi 48 %, a mediana simples basta. Medido contra as
anotações manuais: MAE 0,83 mm, contra 1,85 mm lendo o componente conectado.
"""
import numpy as np


def diametro_do_halo(mask, cx, cy, n_raios=360, passo=1.0):
    """
    Diâmetro do halo do disco centrado em (cx, cy), em pixels.

    ``mask`` é a máscara binária de halos (>127 = halo). Devolve 0.0 quando o
    centro do disco não cai dentro de nenhuma máscara — o caso resistente.
    """
    h, w = mask.shape[:2]
    xi, yi = int(round(cx)), int(round(cy))
    if not (0 <= xi < w and 0 <= yi < h) or mask[yi, xi] <= 127:
        return 0.0

    raios = np.empty(n_raios)
    for k in range(n_raios):
        th = 2 * np.pi * k / n_raios
        ux, uy = np.cos(th), np.sin(th)
        r = 0.0
        while True:
            r += passo
            a, b = int(round(cx + ux * r)), int(round(cy + uy * r))
            if not (0 <= a < w and 0 <= b < h) or mask[b, a] <= 127:
                break
        raios[k] = r
    return 2.0 * float(np.median(raios))


def px_por_mm(discos, diametro_disco_mm=6.0):
    """
    Escala da placa, a partir dos discos anotados.

    ``discos`` é uma lista de (cx, cy, raio_px). O disco de antibiótico mede
    6 mm por norma, então ele é a régua embutida em toda placa. Devolve None
    quando não há disco — sem régua não há milímetro.
    """
    if not discos:
        return None
    raio = float(np.median([d[2] for d in discos]))
    return raio / (diametro_disco_mm / 2.0)


def diametros_da_placa(mask, discos, diametro_disco_mm=6.0):
    """
    [(cx, cy, diametro_mm)] para cada disco; diametro_mm é 0.0 no caso
    resistente e None quando a placa não tem escala.
    """
    escala = px_por_mm(discos, diametro_disco_mm)
    out = []
    for cx, cy, _ in discos:
        d_px = diametro_do_halo(mask, cx, cy)
        out.append((cx, cy, None if escala is None else d_px / escala))
    return out
