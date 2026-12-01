"""WOW (해봉봉): "AI 모델로 만든 드라마가 나오는 순간 와우!"

Visual: in the dark, a glowing teal neural network; out of it unspools a film strip
in a long S-curve, each frame holding a tiny cinematic scene (sunset, city night,
rain, sea, forest, stars) in teal-and-amber grading; one frame in the middle lights
up with a play button and a burst of projector light — the moment it airs.
"""
import os, sys
SKILL = os.environ.get("WOW_SKILL", "")
sys.path.insert(0, os.path.join(SKILL, "scripts"))
from wowlib import Canvas
import numpy as np, cv2

cv = Canvas(scale=0.5, seed=20261121 + 12)
rng = cv.rng
X, Y = cv.grid()
W, H = cv.W, cv.H
cx0, cy0, cx1, cy1 = cv.credits

# --- background ---------------------------------------------------------------------------
img = cv.colorize(cv.fbm(4, 2), [(0, (0.0, 0.01, 0.015)), (1, (0.02, 0.05, 0.06))])
glow = np.zeros_like(img)

# --- neural network at the top ------------------------------------------------------------
n = 70
w = (cv.mask * np.exp(-((Y - 1250) / 380) ** 2) + 1e-6).ravel(); w /= w.sum()
idx = rng.choice(W * H, size=n, p=w)
ny_, nx_ = np.divmod(idx, W)
pts = np.stack([nx_, ny_], 1).astype(np.float32)
for i in range(n):
    if cx0 - 40 < pts[i, 0] < cx1 + 40:
        continue
    d = np.linalg.norm(pts - pts[i], axis=1)
    for j in np.argsort(d)[1:4]:
        if d[j] < 380 and not (cx0 - 40 < pts[j, 0] < cx1 + 40):
            cv2.line(glow, tuple(map(int, pts[i])), tuple(map(int, pts[j])), (0.05, 0.45, 0.50), 2, cv2.LINE_AA)
for (x, y) in pts:
    if cx0 - 40 < x < cx1 + 40:
        continue
    cv2.circle(glow, (int(x), int(y)), int(rng.integers(4, 10)), (0.4, 1.4, 1.5), -1, cv2.LINE_AA)


# --- film strip path: a cubic bezier S-curve ------------------------------------------------
P = np.array([[1880, 1150], [1150, 1900], [2150, 2450], [700, 3450]], np.float32)
tt = np.linspace(0, 1, 4000)[:, None]
curve = ((1 - tt) ** 3) * P[0] + 3 * ((1 - tt) ** 2) * tt * P[1] + 3 * (1 - tt) * tt ** 2 * P[2] + tt ** 3 * P[3]
seg = np.linalg.norm(np.diff(curve, axis=0), axis=1)
arc = np.concatenate([[0], np.cumsum(seg)])
def at(s):
    i = np.clip(np.searchsorted(arc, s), 1, len(curve) - 1)
    p = curve[i]; tng = curve[i] - curve[i - 1]; tng /= np.linalg.norm(tng) + 1e-6
    return p, tng

SW = 230                                        # strip width
STRIP = (0.06, 0.05, 0.05)
# strip body as a thick polyline
cv2.polylines(img, [curve.astype(np.int32)], False, STRIP, SW, cv2.LINE_AA)
cv2.polylines(img, [curve.astype(np.int32)], False, (0.12, 0.10, 0.08), SW, cv2.LINE_AA) if False else None


def scene(kind, w, h):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    v = yy / h
    if kind == 0:   # sunset
        im = np.dstack([0.95 - 0.5 * v, 0.45 - 0.2 * v, 0.25 + 0.15 * v])
        im += np.exp(-(((xx - w * 0.6) / (w * 0.12)) ** 2 + ((yy - h * 0.62) / (h * 0.12)) ** 2))[..., None] * np.array((1.0, 0.8, 0.4))
        im[yy > h * 0.7] = (0.15, 0.10, 0.12)
    elif kind == 1:  # city night
        im = np.dstack([0.02 + 0.05 * v, 0.06 + 0.08 * v, 0.15 + 0.10 * v])
        r = np.random.default_rng(int(w * h) % 9999)
        for _ in range(9):
            bx, bw, bh = r.integers(0, w), r.integers(14, 34), r.integers(int(h * 0.3), int(h * 0.8))
            cv2.rectangle(im, (int(bx), int(h - bh)), (int(bx + bw), h), (0.04, 0.05, 0.08), -1)
            for _ in range(12):
                wx, wy = r.integers(bx + 2, bx + bw - 2), r.integers(h - bh + 4, h - 3)
                cv2.rectangle(im, (int(wx), int(wy)), (int(wx + 2), int(wy + 3)), (1.0, 0.75, 0.35), -1)
    elif kind == 2:  # rain
        im = np.dstack([0.20 + 0.1 * v, 0.28 + 0.1 * v, 0.32 + 0.1 * v])
        r = np.random.default_rng(3)
        for _ in range(60):
            x0, y0 = r.integers(0, w), r.integers(0, h)
            cv2.line(im, (int(x0), int(y0)), (int(x0 - 5), int(y0 + 16)), (0.6, 0.7, 0.75), 1, cv2.LINE_AA)
        im += np.exp(-(((xx - w * 0.3) / (w * 0.1)) ** 2 + ((yy - h * 0.8) / (h * 0.06)) ** 2))[..., None] * np.array((0.9, 0.5, 0.2))
    elif kind == 3:  # sea
        im = np.dstack([0.25 + 0.4 * (1 - v), 0.55 + 0.2 * (1 - v), 0.70 + 0.1 * (1 - v)])
        sea = yy > h * 0.55
        im[sea] = np.array((0.05, 0.35, 0.45)) + 0.05 * np.sin(yy[sea] * 0.8)[..., None]
    elif kind == 4:  # forest
        im = np.dstack([0.70 - 0.3 * v, 0.80 - 0.3 * v, 0.70 - 0.3 * v])
        for k in range(7):
            x = int(w * (k + 0.5) / 7); tH = int(h * (0.45 + 0.2 * np.sin(k * 2.3)))
            cv2.fillPoly(im, [np.array([[x, h - tH], [x - 18, h], [x + 18, h]], np.int32)], (0.05, 0.25, 0.15), cv2.LINE_AA)
    else:            # stars
        im = np.dstack([0.02 + 0.06 * v, 0.02 + 0.03 * v, 0.08 + 0.10 * v])
        r = np.random.default_rng(5)
        for _ in range(60):
            cv2.circle(im, (int(r.integers(0, w)), int(r.integers(0, h))), 1, (1, 1, 0.9), -1)
    # teal-and-amber grade + vignette
    im = np.clip(im, 0, 1).astype(np.float32)
    im = im * (1 - 0.35 * (((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2))[..., None] ** 1
    return np.clip(im, 0, 1)


def place(img, patch, center, tng, mask_only=False):
    h, w = patch.shape[:2]
    ang = np.arctan2(tng[1], tng[0]) + np.pi / 2              # frame axis across the strip
    c, s = np.cos(ang), np.sin(ang)
    # patch x-axis along the strip width (perpendicular to tangent), y-axis along the tangent
    ax = np.array([c, s]); ay = np.array([tng[0], tng[1]])
    o = np.array(center) - ax * w / 2 - ay * h / 2
    A = np.float32([[ax[0], ay[0], o[0]], [ax[1], ay[1], o[1]]])
    warped = cv2.warpAffine(patch, A, (W, H), flags=cv2.INTER_LINEAR)
    m = cv2.warpAffine(np.ones((h, w), np.float32), A, (W, H), flags=cv2.INTER_LINEAR)
    img[:] = img * (1 - m[..., None]) + warped * m[..., None]
    return m


FW, FH, GAP = 170, 150, 26
total = arc[-1]
s = 60.0
k = 0
hero_s = total * 0.47
hero_m = None
while s < total - FH:
    p, tng = at(s + FH / 2)
    hero = abs(s - hero_s) < (FH + GAP) / 2
    patch = scene((k * 5 + 1) % 6 if not hero else 0, FW, FH)
    if hero:
        patch = np.clip(patch * 1.35 + 0.08, 0, 1)
    m = place(img, patch, p, tng)
    if hero:
        hero_m, hero_p = m, p
    s += FH + GAP; k += 1

# sprocket holes on both edges
s = 10.0
while s < total:
    p, tng = at(s)
    nrm = np.array([-tng[1], tng[0]])
    for side in (-1, 1):
        q = p + nrm * side * (SW / 2 - 16)
        hole = np.full((14, 20, 3), (0.80, 0.78, 0.72), np.float32)
        place(img, hole, q, tng)
    s += 34

# --- the hero frame airs: play button + projector burst ---------------------------------------
hx, hy = hero_p
glow += cv2.GaussianBlur(hero_m, (0, 0), 30)[..., None] * np.array((1.2, 0.8, 0.4), np.float32) * 0.5
r, th = cv.polar(hx, hy)
rays = (0.5 + 0.5 * np.cos(th * 18 + cv.fbm(2, 3) * 3)) ** 6 * np.exp(-r / 520) * (r > 140)
glow += rays[..., None] * np.array((0.9, 0.65, 0.3), np.float32)

# --- compose glow layers ----------------------------------------------------------------------
glow = glow + cv2.GaussianBlur(glow, (0, 0), 8) * 0.8 + cv2.GaussianBlur(glow, (0, 0), 30) * 0.4
img = img + glow * 0.8
hdr = np.zeros_like(img)
hdr = cv.stars(hdr, n=1200, color=(0.6, 0.9, 1.0), max_bright=0.8, where=cv.mask + 0.01)
img = np.clip(img + hdr * 0.7, 0, 1)
# play button on top of everything
pb = np.zeros((H, W), np.float32)
cv2.circle(pb, (int(hx), int(hy)), 60, 1.0, -1, cv2.LINE_AA)
pb = cv2.GaussianBlur(pb, (0, 0), 3)
img = img * (1 - 0.55 * pb[..., None])
tri = np.array([[hx - 20, hy - 32], [hx - 20, hy + 32], [hx + 34, hy]], np.int32)
cv2.circle(img, (int(hx), int(hy)), 60, (1.0, 1.0, 1.0), 6, cv2.LINE_AA)
cv2.fillPoly(img, [tri], (1.0, 1.0, 1.0), cv2.LINE_AA)

m = np.zeros((H, W), np.float32)
m[max(0, int(cy0) - 60):int(cy1) + 60, max(0, int(cx0) - 60):int(cx1) + 60] = 1
img *= (1 - 0.3 * cv2.GaussianBlur(m, (0, 0), 80))[..., None]
cv.save((img * 255 + 0.5).astype(np.uint8), sys.argv[1] if len(sys.argv) > 1 else "art.png")
