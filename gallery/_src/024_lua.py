"""WOW (lua): "비눗방울을 가지고 놀았는데, 비눗방울이 무지개빛으로 떠다니는 순간, 그 표면이
유리 느낌 같다고 생각했어요"

Visual: soap bubbles drifting through a soft, deep-blue dusk full of bokeh. Each
bubble is rendered with thin-film interference — swirling rainbow bands whose
colour follows the film's thickness (thinning, darker-gold at the top as it
drains) — a Fresnel rim, a gentle lens-warp of the scene behind, and crisp
window-shaped glints that make the surface read like blown glass.
"""
import os, sys
SKILL = os.environ.get("WOW_SKILL", "")
sys.path.insert(0, os.path.join(SKILL, "scripts"))
from wowlib import Canvas
import numpy as np, cv2

cv = Canvas(scale=0.5, seed=20261121 + 24)
rng = cv.rng
X, Y = cv.grid()
W, H = cv.W, cv.H
cx0, cy0, cx1, cy1 = cv.credits

# --- background: deep blue dusk with soft bokeh --------------------------------------------
v = np.clip((Y - 700) / 2800, 0, 1)[..., None]
bg = np.array((0.02, 0.05, 0.12)) * (1 - v) + np.array((0.10, 0.16, 0.28)) * v
bg += (cv.fbm(5, 3) - 0.5)[..., None] * np.array((0.05, 0.06, 0.08))
bok = np.zeros_like(bg)
for _ in range(110):
    x, y = rng.uniform(400, W), rng.uniform(800, H)
    col = np.array([(1.0, 0.75, 0.45), (0.5, 0.8, 1.0), (0.9, 0.6, 1.0), (0.6, 1.0, 0.85)][rng.integers(4)]) * rng.uniform(0.04, 0.16)
    cv2.circle(bok, (int(x), int(y)), int(rng.uniform(15, 80)), tuple(map(float, col)), -1, cv2.LINE_AA)
bg += cv2.GaussianBlur(bok, (0, 0), 4)
bg = cv.stars(bg, n=900, color=(0.9, 0.95, 1.0), max_bright=0.5, where=cv.mask + 0.01)
img = bg.copy()

F1, F2 = cv.fbm(4, 3), cv.fbm(4, 5)
LAM = np.array([650.0, 530.0, 450.0])

def bubble(img, bx, by, r, seed):
    r_ = np.random.default_rng(seed)
    x0, y0 = int(max(0, bx - r - 6)), int(max(0, by - r - 6))
    x1, y1 = int(min(W, bx + r + 6)), int(min(H, by + r + 6))
    if x1 <= x0 or y1 <= y0: return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    nx, ny = (xx - bx) / r, (yy - by) / r
    d2 = nx * nx + ny * ny
    inside = d2 < 1
    nz = np.sqrt(np.clip(1 - d2, 0, 1))
    # lens: sample the background slightly warped through the bubble
    k = 0.10 * r
    mx_ = np.clip(xx - nx * k * nz, 0, W - 1).astype(np.float32)
    my_ = np.clip(yy - ny * k * nz, 0, H - 1).astype(np.float32)
    behind = cv2.remap(img, mx_, my_, cv2.INTER_LINEAR)
    # film thickness: swirling, thinner at the top (drainage)
    ang = np.arctan2(ny, nx)
    sw = r_.uniform(0, 6)
    t = (F1[y0:y1, x0:x1] * 0.6 + F2[y0:y1, x0:x1] * 0.4)
    d = 380 + 520 * t + 140 * np.sin(ang * 2 + sw + 6 * t) * np.clip(np.sqrt(d2) * 1.5, 0, 1) + 160 * ny
    d = d * (0.55 + 0.45 * np.clip((ny + 1) / 2, 0, 1) ** 0.6)
    cost = np.sqrt(np.clip(1 - (1 - nz ** 2) / 1.33 ** 2, 0, 1))
    phase = 4 * np.pi * 1.33 * d[..., None] * cost[..., None] / LAM
    film = 0.5 - 0.5 * np.cos(phase)                   # reflectance per channel (0..1)
    film = film / (film.mean(-1, keepdims=True) + 0.25) * 0.55   # keep hues vivid, not white
    fres = 0.05 + 0.95 * (1 - nz) ** 2.0
    refl = film * fres[..., None] * 1.25
    # glassy glints: curved window reflections + small sparkle
    win1 = np.exp(-((((nx + 0.38) * 1.0 + (ny + 0.10) * 0.4) / 0.16) ** 2 + (((ny + 0.42) - 0.2 * (nx + 0.38) ** 2) / 0.11) ** 2) ** 1.5)
    win2 = np.exp(-((((nx - 0.45) / 0.10) ** 2 + ((ny - 0.50) / 0.06) ** 2) ** 1.5)) * 0.35
    dot = np.exp(-(((nx + 0.18) / 0.05) ** 2 + ((ny + 0.62) / 0.035) ** 2)) * 0.9
    glint = (win1 + win2 + dot) * inside
    rim = np.exp(-((np.sqrt(d2) - 0.985) / 0.012) ** 2) * 0.55
    col = behind * (0.93 - 0.1 * fres[..., None]) + refl + glint[..., None] * np.array((1.0, 1.0, 1.0)) + rim[..., None] * (0.6 + film)
    a = np.clip((1 - np.sqrt(d2)) * r * 0.8 + 0.0, 0, 1)[..., None]
    a = np.maximum(a, rim[..., None] * 0.0)
    p = img[y0:y1, x0:x1]
    p[:] = p * (1 - a) + col * a

bubbles = [(1640, 2330, 340), (1930, 1760, 150), (1420, 2900, 190), (1960, 2920, 110), (1300, 2350, 70),
           (1780, 1480, 70), (1100, 3250, 120), (2180, 2550, 60), (1560, 1820, 55), (1850, 3260, 80),
           (700, 3330, 60), (1230, 2650, 38), (2050, 2150, 40), (1950, 1250, 45), (1470, 3150, 30), (900, 3050, 34)]
for i, (bx, by, r) in enumerate(sorted(bubbles, key=lambda b: b[2])):
    if cx0 - 30 < bx < cx1 + 30 and cy0 < by < cy1 and r < 70:
        continue
    bubble(img, bx, by, r, seed=i * 13 + 5)

# soft glow around the bright glints + tiny floating droplets
glow = cv2.GaussianBlur(np.clip(img - 0.85, 0, 1), (0, 0), 12) * 1.2
img = img + glow
img = cv.stars(img, n=400, color=(1.0, 1.0, 1.0), max_bright=0.7,
               where=np.exp(-(((X - 1640) / 600) ** 2 + ((Y - 2330) / 800) ** 2)) + 1e-3)

img = np.clip(img, 0, 1)
m = np.zeros((H, W), np.float32)
m[max(0, int(cy0) - 60):int(cy1) + 60, max(0, int(cx0) - 60):int(cx1) + 60] = 1
img *= (1 - 0.35 * cv2.GaussianBlur(m, (0, 0), 70))[..., None]
cv.save((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8), sys.argv[1] if len(sys.argv) > 1 else "art.png")
