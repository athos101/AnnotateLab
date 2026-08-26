"""
detect.py — contour + fitEllipse pre-annotation (replaces HoughCircles).

Uniform for antibiotic disks and inhibition halos: both are found by fitting
an ellipse to image contours. Disks are near-circular; halos may be ellipsoid.
Detected regions are returned as working-shape dicts (source='auto') for the
caller to place into a sidecar; the user then adjusts/relabels them.
"""
import cv2
import numpy as np


def detect(image_path, params=None, default_label='object'):
    """
    Run contour + fitEllipse detection on the image at ``image_path``.

    params (all optional):
        mode        : 'edges' (Canny, good for halos/rings — default) or
                      'threshold' (adaptive threshold, good for faint filled disks)
        clahe       : local contrast boost (CLAHE clip limit) to reveal
                      low-contrast disks before detection (0 = off)
        blur_kernel : Gaussian blur size (odd, default 5)
        canny_lo    : Canny low threshold (default 50)          [edges mode]
        canny_hi    : Canny high threshold (default 150)         [edges mode]
        thresh_block: adaptive-threshold neighborhood, odd (default 51) [threshold mode]
        thresh_c    : adaptive-threshold constant; lower = catches fainter
                      disks (default 5)                          [threshold mode]
        min_radius  : reject ellipses whose mean radius < this (px, default 8)
        max_radius  : reject ellipses whose mean radius > this (0 = no cap)
        max_aspect  : reject elongated fits whose axis ratio (long/short)
                      exceeds this — filters streaks/lines (0 = no filter)
        dilate      : edge dilation iterations to close gaps (default 1)

    Returns (regions, meta) where regions is a list of working-shape dicts and
    meta is {'width', 'height'}.
    """
    params = params or {}

    bgr = cv2.imread(image_path)
    if bgr is None:
        raise ValueError(f'Could not read image: {image_path}')

    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    # Local contrast enhancement to reveal faint / low-contrast disks.
    clahe_clip = float(params.get('clahe', 0))
    if clahe_clip > 0:
        gray = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8)).apply(gray)

    blur_k = int(params.get('blur_kernel', 5))
    if blur_k > 1:
        blur_k = blur_k if blur_k % 2 == 1 else blur_k + 1
        gray = cv2.GaussianBlur(gray, (blur_k, blur_k), 0)

    if params.get('mode') == 'threshold':
        # Segment filled (typically dark) disks by adaptive threshold — robust
        # to low contrast and uneven illumination where edge gradients vanish.
        block = int(params.get('thresh_block', 51))
        if block % 2 == 0:
            block += 1
        block = max(3, block)
        C = float(params.get('thresh_c', 5))
        mask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                     cv2.THRESH_BINARY_INV, block, C)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    else:
        canny_lo = float(params.get('canny_lo', 50))
        canny_hi = float(params.get('canny_hi', 150))
        mask = cv2.Canny(gray, canny_lo, canny_hi)
        dilate_iter = int(params.get('dilate', 1))
        if dilate_iter > 0:
            mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=dilate_iter)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    min_radius = float(params.get('min_radius', 8))
    max_radius = float(params.get('max_radius', 0))   # 0 = no cap
    max_aspect = float(params.get('max_aspect', 0))   # 0 = no filter

    regions = []
    for cnt in contours:
        if len(cnt) < 5:                 # fitEllipse needs >= 5 points
            continue
        (cx, cy), (axis_a, axis_b), angle = cv2.fitEllipse(cnt)
        rx, ry = axis_a / 2.0, axis_b / 2.0
        mean_r = (rx + ry) / 2.0
        if mean_r < min_radius:
            continue
        if max_radius > 0 and mean_r > max_radius:
            continue
        # Reject elongated fits (streaks/lines): long axis / short axis.
        if max_aspect > 0:
            lo, hi = min(rx, ry), max(rx, ry)
            if lo <= 0 or (hi / lo) > max_aspect:
                continue
        # Reject fits whose center falls outside the image (degenerate contours).
        if not (0 <= cx <= w and 0 <= cy <= h):
            continue
        regions.append({
            'geometry': 'ellipse',
            'label':    default_label,
            'source':   'auto',
            'data': {
                'cx': round(float(cx), 1), 'cy': round(float(cy), 1),
                'rx': round(float(rx), 1), 'ry': round(float(ry), 1),
                'angle': round(float(angle), 1),
            },
        })

    return regions, {'width': w, 'height': h}
