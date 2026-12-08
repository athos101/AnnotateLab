"""
detect.py — contour + fitEllipse pre-annotation (replaces HoughCircles).

Uniform for antibiotic disks and inhibition halos: both are found by fitting
an ellipse to image contours. Disks are near-circular; halos may be ellipsoid.
Detected regions are returned as working-shape dicts (source='auto') for the
caller to place into a sidecar; the user then adjusts/relabels them.
"""
import cv2
import numpy as np


# ── antibiotic disks ─────────────────────────────────────────────────────
# Tuned on 22 phone photos (261 disks). Radii are fractions of the image's long
# side, so they assume the plate fills most of the frame.
DISK_WORK_SIDE = 2048            # long side the detector works at
DISK_RADIUS_RANGE = (0.0095, 0.0170)
DISK_MIN_BRIGHTNESS = 150        # 80th percentile of the interior: white paper
DISK_MIN_PAPER = 0.60            # fraction of the interior that is paper
DISK_INK_RANGE = (0.025, 0.27)   # printed acronym: some dark pixels, not many
DISK_MAX_TEXTURE = 0.16          # paper is smooth; agar and glare edges are not
DISK_MIN_EDGE = 0.60             # fraction of the rim brighter inside than outside


def _detect_disks(bgr, min_radius=0, max_radius=0):
    """Bright, smooth, printed circles. Returns [(cx, cy, r)] in image pixels."""
    scale = min(1.0, DISK_WORK_SIDE / max(bgr.shape[:2]))
    if scale < 1:
        bgr = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    rmin = int(min_radius * scale) or max(3, int(max(h, w) * DISK_RADIUS_RANGE[0]))
    rmax = int(round(max_radius * scale)) or int(round(max(h, w) * DISK_RADIUS_RANGE[1]))
    rmax = max(rmax, rmin + 1)

    circles = cv2.HoughCircles(
        cv2.GaussianBlur(gray, (5, 5), 0), cv2.HOUGH_GRADIENT, dp=1,
        minDist=max(1, int(rmin * 1.2)), param1=60, param2=12,
        minRadius=rmin, maxRadius=rmax)
    if circles is None:
        return []

    grad = cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0),
                         cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    angles = np.linspace(0, 2 * np.pi, 72, endpoint=False)

    candidates = []
    for x, y, r in circles[0]:
        half = int(r)
        x0, y0 = int(round(float(x))), int(round(float(y)))
        if x0 - half < 0 or y0 - half < 0 or x0 + half >= w or y0 + half >= h:
            continue
        yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
        inside = np.hypot(xx, yy) < r * 0.8
        window = (slice(y0 - half, y0 + half + 1), slice(x0 - half, x0 + half + 1))
        pixels = gray[window][inside]
        bright = np.percentile(pixels, 80)
        if bright < DISK_MIN_BRIGHTNESS:
            continue
        paper = np.mean(pixels > 0.8 * bright)
        ink = np.mean(pixels < 0.65 * bright)
        texture = np.percentile(grad[window][inside], 40) / bright
        if (paper < DISK_MIN_PAPER or texture > DISK_MAX_TEXTURE
                or not DISK_INK_RANGE[0] <= ink <= DISK_INK_RANGE[1]):
            continue

        def ring(factor):
            px = np.clip((x + factor * r * np.cos(angles)).astype(int), 0, w - 1)
            py = np.clip((y + factor * r * np.sin(angles)).astype(int), 0, h - 1)
            return gray[py, px].astype(float)

        edge = np.mean(ring(0.82) - ring(1.22) > 20)
        if edge >= DISK_MIN_EDGE:
            candidates.append((edge, x, y, r))

    kept = []
    for _, x, y, r in sorted(candidates, key=lambda c: -c[0]):
        if all(np.hypot(x - kx, y - ky) > 1.6 * max(r, kr) for kx, ky, kr in kept):
            kept.append((x, y, r))
    return [(x / scale, y / scale, r / scale) for x, y, r in kept]


# ── one disk at a clicked point ─────────────────────────────────────────
# The click already says where the disk is, so a plain Hough on a small crop is
# enough. Sizes are for a 4096 px long side; other images are rescaled to match.
CLICK_REF_SIDE = 4096
CLICK_HALF = 150                 # half side of the square crop
CLICK_RADIUS_RANGE = (48, 72)


def find_disk_at(image_path, x, y):
    """(cx, cy, r) of the strongest circle containing (x, y), or None."""
    gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f'Could not read image: {image_path}')
    h, w = gray.shape
    if not (0 <= x <= w and 0 <= y <= h):
        return None
    scale = max(h, w) / CLICK_REF_SIDE
    side = 2 * CLICK_HALF
    # Maps the square around the click onto a side x side crop, click at centre.
    to_image = np.float32([[scale, 0, x - CLICK_HALF * scale],
                           [0, scale, y - CLICK_HALF * scale]])
    crop = cv2.warpAffine(gray, to_image, (side, side),
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)
    circles = cv2.HoughCircles(
        cv2.GaussianBlur(crop, (13, 13), 0), cv2.HOUGH_GRADIENT, dp=1,
        minDist=30, param1=100, param2=20,
        minRadius=CLICK_RADIUS_RANGE[0], maxRadius=CLICK_RADIUS_RANGE[1])
    if circles is None:
        return None
    for cx, cy, r in circles[0]:         # strongest first
        if np.hypot(cx - CLICK_HALF, cy - CLICK_HALF) < r:
            return (float(x + (cx - CLICK_HALF) * scale),
                    float(y + (cy - CLICK_HALF) * scale), float(r * scale))
    return None


def detect(image_path, params=None, default_label='object'):
    """
    Run contour + fitEllipse detection on the image at ``image_path``.

    params (all optional):
        mode        : 'disks' (antibiotic disks; uses only min/max_radius,
                      0 = automatic), 'edges' (Canny, good for halos/rings —
                      default) or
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

    if params.get('mode') == 'disks':
        found = _detect_disks(bgr, float(params.get('min_radius', 0)),
                              float(params.get('max_radius', 0)))
        regions = [{
            'geometry': 'ellipse',
            'label':    default_label,
            'source':   'auto',
            'data': {'cx': round(float(x), 1), 'cy': round(float(y), 1),
                     'rx': round(float(r), 1), 'ry': round(float(r), 1),
                     'angle': 0.0},
        } for x, y, r in found]
        return regions, {'width': w, 'height': h}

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

    min_radius = float(params.get('min_radius') or 8)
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
