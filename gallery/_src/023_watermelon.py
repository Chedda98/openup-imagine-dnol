"""WOW (watermelon): "동생이랑 어젯밤에 찹쌀떡 먹었는데 너무 맛있어서 또 먹고 싶다 — 특히 청포도 찹쌀떡!"

Visual: a cosy late-night snack under a crescent moon. On a little plate, two soft,
powdery chapssal-tteok — one whole, one cut open to reveal a juicy, glistening
green grape wrapped in white cream. Two spoons side by side (me and my sibling),
plump green grapes floating up into the night like a sweet daydream of "one more".
"""
import os, sys
SKILL = os.environ.get("WOW_SKILL", "")
sys.path.insert(0, os.path.join(SKILL, "scripts"))
from wowlib import Canvas
import numpy as np, cv2

cv = Canvas(scale=0.5, seed=20261121 + 23)
rng = cv.rng
X, Y = cv.grid()
W, H = cv.W, cv.H
cx0, cy0, cx1, cy1 = cv.credits
TB = 2700.0                                   # table edge
L = np.array([-0.5, -0.65, 0.58]); L /= np.linalg.norm(L)

# --- night room ---------------------------------------------------------------------------
v = np.clip(Y / TB, 0, 1)[..., None]
img = np.array((0.03, 0.05, 0.12)) * (1 - v) + np.array((0.10, 0.12, 0.22)) * v
img += cv.fbm(4, 3)[..., None] * 0.03
# window with crescent moon
wx0, wy0, wx1, wy1 = 1640, 1250, 1990, 1800
win = np.zeros((H, W), np.float32); cv2.rectangle(win, (wx0, wy0), (wx1, wy1), 1.0, -1)
sky = np.array((0.04, 0.08, 0.20)) + 0.08 * np.clip((Y - wy0) / (wy1 - wy0), 0, 1)[..., None]
img = img * (1 - win[..., None]) + sky * win[..., None]
st = cv.stars(np.zeros_like(img), n=2500, color=(1, 1, 0.9), max_bright=0.9, where=win + 1e-4)
img += st * win[..., None]
mx, my = 1880, 1400
moon = np.clip(70 - np.hypot(X - mx, Y - my), 0, 1) * (1 - np.clip(62 - np.hypot(X - mx + 30, Y - my + 18), 0, 1))
img = img * (1 - moon[..., None]) + np.array((1.0, 0.95, 0.75)) * moon[..., None]
glow = np.exp(-np.hypot(X - mx, Y - my) / 120)[..., None] * np.array((0.25, 0.22, 0.12)) * win[..., None]
img += glow
cv2.rectangle(img, (wx0, wy0), (wx1, wy1), (0.16, 0.13, 0.12), 14)
cv2.line(img, ((wx0 + wx1) // 2, wy0), ((wx0 + wx1) // 2, wy1), (0.16, 0.13, 0.12), 10)
cv2.line(img, (wx0, (wy0 + wy1) // 2), (wx1, (wy0 + wy1) // 2), (0.16, 0.13, 0.12), 10)
# warm lamp light from the left on the table area
lamp = np.exp(-(((X - 1300) / 900) ** 2 + ((Y - 2700) / 700) ** 2))[..., None]
img += lamp * np.array((0.40, 0.28, 0.15))

# --- table -----------------------------------------------------------------------------------
tm = (Y >= TB)[..., None].astype(np.float32)
t = np.clip((Y - TB) / (H - TB), 0, 1)[..., None]
table = np.array((0.42, 0.28, 0.20)) * (0.75 + 0.25 * cv.fbm(4, 6)[..., None]) * (0.8 + 0.3 * t) + lamp * np.array((0.25, 0.15, 0.06))
img = img * (1 - tm) + table * tm
cv2.line(img, (0, int(TB)), (W, int(TB)), (0.55, 0.40, 0.30), 4, cv2.LINE_AA)

# --- shaded primitives ----------------------------------------------------------------------
def blob(img, x, y, rx, ry, col, spec=40, spec_k=0.6, rim=0.2, alpha=1.0, sss=None, amb=0.35, dk=0.7):
    x0, x1 = int(max(0, x - rx - 3)), int(min(W, x + rx + 4)); y0, y1 = int(max(0, y - ry - 3)), int(min(H, y + ry + 4))
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    nx, ny = (xx - x) / rx, (yy - y) / ry
    d2 = nx * nx + ny * ny
    nz = np.sqrt(np.clip(1 - d2, 0, 1))
    diff = np.clip(nx * L[0] + ny * L[1] + nz * L[2], 0, 1)
    Hh = L + np.array([0, 0, 1.0]); Hh /= np.linalg.norm(Hh)
    sp = np.clip(nx * Hh[0] + ny * Hh[1] + nz * Hh[2], 0, 1) ** spec
    c = np.array(col)
    sh = (amb + dk * diff)[..., None] * c + sp[..., None] * spec_k + ((1 - nz) ** 3)[..., None] * rim
    if sss is not None:
        sh += ((1 - nz) ** 2)[..., None] * np.array(sss)
    a = np.clip((1 - np.sqrt(d2)) * min(rx, ry), 0, 1)[..., None] * alpha
    img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - a) + sh * a

def grape(img, x, y, r):
    blob(img, x, y, r, r * 1.08, (0.55, 0.85, 0.30), spec=60, spec_k=1.0, rim=0.0, sss=(0.25, 0.35, 0.05))
    cv2.circle(img, (int(x - r * 0.35), int(y - r * 0.4)), max(2, int(r * 0.14)), (1, 1, 0.95), -1, cv2.LINE_AA)

# --- plate ------------------------------------------------------------------------------------
pcx, pcy = 1620, 2860
sh = np.zeros((H, W), np.float32); cv2.ellipse(sh, (pcx + 30, pcy + 40), (560, 130), 0, 0, 360, 1.0, -1, cv2.LINE_AA)
img *= (1 - 0.5 * cv2.GaussianBlur(sh, (0, 0), 25))[..., None]
cv2.ellipse(img, (pcx, pcy), (540, 140), 0, 0, 360, (0.86, 0.88, 0.90), -1, cv2.LINE_AA)
cv2.ellipse(img, (pcx, pcy - 6), (430, 100), 0, 0, 360, (0.94, 0.95, 0.97), -1, cv2.LINE_AA)
cv2.ellipse(img, (pcx, pcy), (540, 140), 0, 0, 360, (0.70, 0.72, 0.78), 3, cv2.LINE_AA)

# --- whole mochi (back right) -------------------------------------------------------------
sh = np.zeros((H, W), np.float32); cv2.ellipse(sh, (1830, 2870), (230, 50), 0, 0, 360, 1.0, -1, cv2.LINE_AA)
img *= (1 - 0.35 * cv2.GaussianBlur(sh, (0, 0), 15))[..., None]
blob(img, 1830, 2720, 240, 175, (0.99, 0.97, 0.95), spec=12, spec_k=0.12, rim=0.04, amb=0.72, dk=0.32)
blob(img, 1830, 2680, 150, 110, (0.72, 0.92, 0.50), spec=30, spec_k=0.1, alpha=0.20, amb=0.8, dk=0.2)   # grape showing through

# --- cut mochi (front left): dome back + cross-section face ---------------------------------
mx2, my2 = 1440, 2730
sh = np.zeros((H, W), np.float32); cv2.ellipse(sh, (mx2 + 20, 2880), (250, 55), 0, 0, 360, 1.0, -1, cv2.LINE_AA)
img *= (1 - 0.35 * cv2.GaussianBlur(sh, (0, 0), 15))[..., None]
blob(img, mx2 + 40, my2 - 10, 230, 170, (0.99, 0.97, 0.95), spec=12, spec_k=0.12, rim=0.04, amb=0.72, dk=0.32)
# cut face (flat ellipse facing viewer)
face = np.zeros((H, W), np.float32); cv2.ellipse(face, (mx2, my2), (205, 160), -8, 0, 360, 1.0, -1, cv2.LINE_AA)
img = img * (1 - face[..., None]) + np.array((0.97, 0.96, 0.93)) * face[..., None]
cream = np.zeros((H, W), np.float32); cv2.ellipse(cream, (mx2 + 4, my2 + 4), (182, 140), -8, 0, 360, 1.0, -1, cv2.LINE_AA)
img = img * (1 - cream[..., None]) + np.array((1.0, 0.99, 0.93)) * cream[..., None]
cv2.ellipse(img, (mx2 + 4, my2 + 4), (182, 140), -8, 0, 360, (0.92, 0.90, 0.85), 2, cv2.LINE_AA)
# halved grape: translucent juicy flesh with radial veins + gloss
gx, gy, grx, gry = mx2 + 8, my2 + 6, 150, 120
gm = np.zeros((H, W), np.float32); cv2.ellipse(gm, (gx, gy), (grx, gry), -8, 0, 360, 1.0, -1, cv2.LINE_AA)
rr = np.hypot((X - gx) / grx, (Y - gy) / gry)
flesh = np.array((0.80, 0.95, 0.55)) * (1 - 0.25 * rr[..., None]) + np.array((-0.25, -0.12, -0.20)) * (rr[..., None] ** 4) + 0.06 * cv.fbm(3, 30)[..., None]
img = img * (1 - gm[..., None]) + flesh * gm[..., None]
cv2.ellipse(img, (gx, gy), (grx, gry), -8, 0, 360, (0.45, 0.68, 0.22), 4, cv2.LINE_AA)
cv2.ellipse(img, (gx, gy), (40, 30), -8, 0, 360, (0.88, 0.98, 0.70), -1, cv2.LINE_AA)
gl = np.zeros_like(img)
cv2.ellipse(gl, (gx - 60, gy - 50), (50, 18), -30, 0, 360, (0.9, 0.9, 0.85), -1, cv2.LINE_AA)
cv2.circle(gl, (gx + 48, gy + 30), 7, (0.7, 0.7, 0.65), -1, cv2.LINE_AA)
img += cv2.GaussianBlur(gl, (0, 0), 3)
# juice drop
cv2.ellipse(img, (gx + 60, my2 + 150), (12, 8), 0, 0, 360, (0.65, 0.88, 0.40), -1, cv2.LINE_AA)
# powder dusting
dust = np.zeros((H, W), np.float32)
for _ in range(900):
    a = rng.uniform(0, 2 * np.pi); d = rng.uniform(0.0, 1.35)
    ox, oy, rx_, ry_ = [(mx2 + 40, my2 - 10, 240, 175), (1830, 2720, 250, 180)][rng.integers(2)]
    px, py = ox + np.cos(a) * rx_ * d, oy + np.sin(a) * ry_ * d * 0.8 + (0 if d < 1 else 60)
    cv2.circle(dust, (int(px), int(py)), 1, float(rng.uniform(0.3, 0.8)), -1)
img = img * (1 - 0.6 * dust[..., None]) + 0.6 * dust[..., None]

# --- two spoons side by side (me & my sibling) ---------------------------------------------
for k, (sx, sy, ang) in enumerate([(1250, 3080, -12), (1330, 3140, -4)]):
    c, s_ = np.cos(np.radians(ang)), np.sin(np.radians(ang))
    hx, hy = sx + c * 420, sy + s_ * 420
    cv2.line(img, (int(sx + c * 70), int(sy + s_ * 70)), (int(hx), int(hy)), (0.78, 0.80, 0.84), 16, cv2.LINE_AA)
    blob(img, sx, sy, 80, 46, (0.80, 0.82, 0.86), spec=30, spec_k=0.8, rim=0.1)

# --- floating grapes drifting up into the night ----------------------------------------
for (x, y, r) in [(1760, 2250, 62), (1600, 2050, 44), (1880, 1980, 36), (1700, 1860, 28), (1830, 2120, 30),
                  (1560, 2320, 34), (1960, 2350, 26)]:
    if cx0 - 40 < x < cx1 + 40: continue
    grape(img, x, y, r * 1.45)
# little stem + leaf on the biggest
cv2.line(img, (1760, 2250 - 66), (1772, 2250 - 100), (0.35, 0.45, 0.15), 6, cv2.LINE_AA)
cv2.ellipse(img, (1805, 2250 - 104), (36, 15), -20, 0, 360, (0.30, 0.60, 0.22), -1, cv2.LINE_AA)
sp = cv.stars(np.zeros_like(img), n=300, color=(1, 1, 0.85), max_bright=0.8,
              where=np.exp(-(((X - 1750) / 350) ** 2 + ((Y - 2150) / 350) ** 2)) + 1e-4)
img += sp

img = np.clip(img, 0, 1)
m = np.zeros((H, W), np.float32)
m[max(0, int(cy0) - 60):int(cy1) + 60, max(0, int(cx0) - 60):int(cx1) + 60] = 1
img *= (1 - 0.35 * cv2.GaussianBlur(m, (0, 0), 70))[..., None]
cv.save((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8), sys.argv[1] if len(sys.argv) > 1 else "art.png")
