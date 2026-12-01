"""WOW (황성향): "-4도의 영하의 날씨를 이기고 10K를 완주했을 때"

Visual: an icy blue winter dawn. A long frosted road runs from the foreground all
the way to the horizon, kilometre flags lining the way, bare frosted trees, snow
drifting through the air. At the end of the road the finish arch glows against a
warm sunrise, and a small runner crosses it with arms raised — cold all around,
warmth bursting at the finish.
"""
import os, sys
SKILL = os.environ.get("WOW_SKILL", "")
sys.path.insert(0, os.path.join(SKILL, "scripts"))
from wowlib import Canvas
import numpy as np, cv2

cv = Canvas(scale=0.5, seed=20261121 + 20)
rng = cv.rng
X, Y = cv.grid()
W, H = cv.W, cv.H
cx0, cy0, cx1, cy1 = cv.credits
HZ, VX = 2160.0, 1660.0

def road_at(y):
    t = np.clip((y - HZ) / (H - HZ), 0, 1)
    return VX - 420 * t ** 1.2, 22 + 950 * t          # centre x, half width

# --- sky: icy blue with a warm sunrise behind the finish -----------------------------------
v = np.clip(Y / HZ, 0, 1)[..., None]
img = np.array((0.10, 0.16, 0.30)) * (1 - v) + np.array((0.55, 0.68, 0.82)) * v
r, th = cv.polar(VX, HZ - 20)
sun = np.exp(-(r / 380) ** 1.3)[..., None]
img = img * (1 - 0.85 * sun) + np.array((1.0, 0.72, 0.42)) * 0.95 * sun
img += np.exp(-(r / 70) ** 2)[..., None] * np.array((1.0, 0.95, 0.8))
rays = (0.5 + 0.5 * np.cos(th * 20 + cv.fbm(2, 3) * 2)) ** 10 * np.exp(-r / 700) * (Y < HZ)
img += rays[..., None] * np.array((1.0, 0.8, 0.5)) * 0.25
# distant frosted hills
xs = np.arange(W, dtype=np.float32)
hill = HZ - 40 - 60 * (0.5 + 0.5 * np.sin(xs / 330 + 1)) * (0.6 + 0.4 * np.sin(xs / 90))
hm = np.clip((Y - hill[None, :]) / 2, 0, 1)[..., None] * (Y < HZ + 5)[..., None]
img = img * (1 - hm) + (np.array((0.60, 0.68, 0.80)) * 0.8 + sun * np.array((0.3, 0.15, 0.0))) * hm

# --- snowy ground + road ------------------------------------------------------------------
gm = (Y >= HZ)[..., None].astype(np.float32)
t = np.clip((Y - HZ) / (H - HZ), 0, 1)
snow = np.array((0.80, 0.86, 0.95)) * (0.85 + 0.15 * cv.fbm(5, 6)[..., None]) * (0.9 + 0.1 * t[..., None])
snow = snow + np.exp(-(r / 600))[..., None] * np.array((0.18, 0.08, -0.02))
img = img * (1 - gm) + snow * gm
c, hw = road_at(Y)
rd = np.clip((hw - np.abs(X - c)) / 2, 0, 1) * (Y >= HZ)
asph = np.array((0.22, 0.25, 0.32)) * (0.8 + 0.3 * cv.fbm(4, 8)[..., None])
frost = np.clip((cv.fbm(6, 40) - 0.5) / 0.25, 0, 1)[..., None] * 0.10
asph = asph + frost + np.exp(-(r / 500))[..., None] * np.array((0.35, 0.18, 0.05))      # sunrise sheen
img = img * (1 - rd[..., None]) + asph * rd[..., None]
# centre dashes in perspective
for k in range(30):
    z0, z1 = 1 + k * 0.9, 1 + k * 0.9 + 0.45
    y0, y1 = HZ + (H - HZ) / z0 ** 1.0, HZ + (H - HZ) / z1 ** 1.0
    if y0 - y1 < 1.5: break
    pts = []
    for yy, side in [(y0, -1), (y0, 1), (y1, 1), (y1, -1)]:
        cc, hh = road_at(yy); pts.append((cc + side * hh * 0.018, yy))
    cv2.fillPoly(img, [np.array(pts, np.int32)], (0.95, 0.85, 0.55), cv2.LINE_AA)

# --- bare frosted trees along both sides -----------------------------------------------
def tree(img, x, y, h, col, depth=0, ang=-np.pi / 2):
    if depth > 6 or h < 3: return
    x2, y2 = x + np.cos(ang) * h, y + np.sin(ang) * h
    cv2.line(img, (int(x), int(y)), (int(x2), int(y2)), col, max(1, int(h / 12)), cv2.LINE_AA)
    for da in (-0.45, 0.35):
        tree(img, x2, y2, h * rng.uniform(0.62, 0.78), col, depth + 1, ang + da + rng.normal(0, 0.15))
for k in range(16):
    z = 1 + k * 0.75
    y = HZ + (H - HZ) / z
    cc, hh = road_at(y)
    s = (y - HZ) / (H - HZ)
    for side in (-1, 1):
        x = cc + side * (hh + 60 + 260 * s)
        if 0 <= x < W and not (cx0 - 80 < x < cx1 + 80 and y - 900 * s < cy1):
            col = tuple(float(a) for a in np.array((0.30, 0.34, 0.45)) * (0.6 + 0.6 * (1 - s)) + 0.25 * (1 - s))
            tree(img, x, y, 40 + 420 * s, col)
            cv2.ellipse(img, (int(x), int(y)), (int(8 + 60 * s), int(2 + 10 * s)), 0, 0, 360, (0.95, 0.97, 1.0), -1, cv2.LINE_AA)

# --- kilometre flags along the left edge ------------------------------------------------
for k in range(1, 10):
    z = 0.9 + k * 0.85
    y = HZ + (H - HZ) / z
    cc, hh = road_at(y); s = (y - HZ) / (H - HZ)
    x = cc - hh - 20 - 30 * s
    ph = 30 + 330 * s
    cv2.line(img, (int(x), int(y)), (int(x), int(y - ph)), (0.25, 0.25, 0.30), max(1, int(2 + 6 * s)), cv2.LINE_AA)
    fw = 10 + 110 * s
    flag = np.array([[x, y - ph], [x + fw, y - ph + fw * 0.3], [x, y - ph + fw * 0.6]], np.int32)
    cv2.fillPoly(img, [flag], (1.0, 0.45, 0.20), cv2.LINE_AA)

# --- the finish arch and the runner -----------------------------------------------------
ay = HZ + 70
ac, ah = road_at(ay)
L, R = int(ac - ah - 18), int(ac + ah + 18)
top = int(ay - 150)
glow = np.zeros_like(img)
for x in (L, R):
    cv2.rectangle(img, (x - 5, top), (x + 5, int(ay)), (0.15, 0.12, 0.15), -1)
cv2.rectangle(img, (L - 8, top - 26), (R + 8, top + 8), (0.12, 0.10, 0.12), -1)
for i in range((R - L) // 8 + 2):                   # chequered banner
    for j in range(2):
        if (i + j) % 2 == 0:
            cv2.rectangle(img, (L - 8 + i * 8, top - 26 + j * 16), (L - 8 + i * 8 + 8, top - 26 + j * 16 + 16), (0.95, 0.95, 0.95), -1)
cv2.rectangle(glow, (L - 8, top - 26), (R + 8, top + 8), (0.6, 0.4, 0.15), 2)
# runner silhouette with arms up
rx, ry, sc = ac + 6, ay - 2, 1.0
sil = (0.06, 0.05, 0.08)
cv2.circle(img, (int(rx), int(ry - 58 * sc)), int(7 * sc), sil, -1, cv2.LINE_AA)
cv2.line(img, (int(rx), int(ry - 50 * sc)), (int(rx), int(ry - 24 * sc)), sil, 6, cv2.LINE_AA)
cv2.line(img, (int(rx), int(ry - 46 * sc)), (int(rx - 16 * sc), int(ry - 74 * sc)), sil, 4, cv2.LINE_AA)
cv2.line(img, (int(rx), int(ry - 46 * sc)), (int(rx + 16 * sc), int(ry - 74 * sc)), sil, 4, cv2.LINE_AA)
cv2.line(img, (int(rx), int(ry - 24 * sc)), (int(rx - 12 * sc), int(ry)), sil, 5, cv2.LINE_AA)
cv2.line(img, (int(rx), int(ry - 24 * sc)), (int(rx + 14 * sc), int(ry - 6 * sc)), sil, 5, cv2.LINE_AA)
glow += np.exp(-(((X - rx) / 90) ** 2 + ((Y - ry + 40) / 110) ** 2))[..., None] * np.array((0.5, 0.32, 0.1))
img += glow + cv2.GaussianBlur(glow, (0, 0), 10)
# a burst of confetti-like sparks from the finish
for _ in range(160):
    a = rng.uniform(-np.pi, 0); d = rng.uniform(40, 420)
    px, py = rx + np.cos(a) * d * 1.3, ry - 60 + np.sin(a) * d
    col = [(1.0, 0.85, 0.4), (1.0, 0.5, 0.3), (0.6, 0.85, 1.0), (1.0, 1.0, 1.0)][rng.integers(4)]
    cv2.circle(img, (int(px), int(py)), int(rng.integers(2, 5)), tuple(c * 0.9 for c in col), -1, cv2.LINE_AA)

# --- falling snow + cold air haze -----------------------------------------------------------
snowL = np.zeros((H, W), np.float32)
for _ in range(2200):
    x, y = rng.uniform(0, W), rng.uniform(0, H)
    rr = rng.choice([1, 1, 2, 2, 3, 5]) 
    cv2.circle(snowL, (int(x), int(y)), int(rr), float(rng.uniform(0.4, 1.0)), -1, cv2.LINE_AA)
snowL = cv2.GaussianBlur(snowL, (0, 0), 1.0)
img = img * (1 - 0.8 * snowL[..., None]) + 0.8 * snowL[..., None] * np.array((0.95, 0.97, 1.0))
haze = np.exp(-np.abs(Y - HZ) / 180)[..., None] * 0.25
img = img * (1 - haze) + np.array((0.85, 0.85, 0.90)) * haze

img = np.clip(img, 0, 1)
m = np.zeros((H, W), np.float32)
m[max(0, int(cy0) - 60):int(cy1) + 60, max(0, int(cx0) - 60):int(cx1) + 60] = 1
img *= (1 - 0.5 * cv2.GaussianBlur(m, (0, 0), 70))[..., None]
cv.save((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8), sys.argv[1] if len(sys.argv) > 1 else "art.png")
