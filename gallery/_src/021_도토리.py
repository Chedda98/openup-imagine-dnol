"""WOW (도토리): "3일 걸린다는 배송이 다음날 아침 출근 전에 와 있을 때!"

Visual: the blue hour just before dawn. Over a sleeping city skyline, a streak of
golden light — the parcel's overnight journey — swoops down out of the sky in one
fast arc, speed lines trailing behind it, and lands at the doorstep. There sits a
humble cardboard box, light spilling from its seams like a treasure chest, while
the first warm glow of morning rises over the rooftops.
"""
import os, sys
SKILL = os.environ.get("WOW_SKILL", "")
sys.path.insert(0, os.path.join(SKILL, "scripts"))
from wowlib import Canvas
import numpy as np, cv2

cv = Canvas(scale=0.5, seed=20261121 + 21)
rng = cv.rng
X, Y = cv.grid()
W, H = cv.W, cv.H
cx0, cy0, cx1, cy1 = cv.credits
HZ = 2350.0

# --- blue-hour sky with dawn warming the horizon -------------------------------------------
v = np.clip(Y / HZ, 0, 1)[..., None]
hdr = np.array((0.01, 0.015, 0.05)) * (1 - v) + np.array((0.08, 0.10, 0.25)) * v
dawn = np.exp(-((Y - HZ) / 260) ** 2)[..., None] * np.exp(-((X - 2100) / 900) ** 2)[..., None]
hdr += dawn * np.array((0.55, 0.28, 0.12))
hdr = cv.stars(hdr, n=1200, color=(0.8, 0.85, 1.0), max_bright=0.6,
               where=np.clip(1 - Y / HZ, 0, 1) ** 1.5 * cv.mask + 0.001)

# --- sleeping city skyline -----------------------------------------------------------------
x = 300
city = np.zeros_like(hdr)
while x < W:
    bw = rng.integers(40, 120); bh = rng.integers(60, 360)
    cv2.rectangle(hdr, (int(x), int(HZ - bh)), (int(x + bw), int(HZ + 400)), (0.012, 0.014, 0.03), -1)
    for _ in range(int(bw * bh / 900)):
        if rng.random() < 0.25:
            wx, wy = rng.integers(x + 4, x + bw - 8), rng.integers(HZ - bh + 6, HZ - 6)
            cv2.rectangle(city, (int(wx), int(wy)), (int(wx + 5), int(wy + 7)), (1.0, 0.75, 0.4), -1)
    x += bw + rng.integers(2, 14)
hdr += city * 0.5

# --- floor / doorstep in front --------------------------------------------------------------
FL = 2560.0
fm = np.clip((Y - FL) / 2, 0, 1)[..., None]
t = np.clip((Y - FL) / (H - FL), 0, 1)
tiles = (np.abs(((X - 1550) / (1 + 3 * t)) % 90 - 45) < 2) | (np.abs((np.log1p(t * 8) * 9) % 1 - 0.5) < 0.03)
floor = np.array((0.05, 0.05, 0.07)) * (0.6 + 0.6 * t[..., None]) + tiles[..., None] * 0.02
hdr = hdr * (1 - fm) + floor * fm

# --- the parcel (isometric cardboard box) --------------------------------------------------
bx, by, s = 1560.0, 2900.0, 300.0         # bottom-front corner, size
def P(u, v_, w):                            # iso: u right, v left, w up
    return (bx + (u - v_) * s * 0.87, by - (u + v_) * s * 0.5 - w * s * 0.85)
def poly(pts):
    return np.array([P(*p) for p in pts], np.int32)
top = poly([(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)])
right = poly([(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)])
left = poly([(0, 0, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1)])
# shadow
sh = np.zeros((H, W), np.float32)
cv2.ellipse(sh, (int(bx), int(by - s * 0.5)), (int(s * 1.1), int(s * 0.62)), 0, 0, 360, 1.0, -1, cv2.LINE_AA)
hdr *= (1 - 0.8 * cv2.GaussianBlur(sh, (0, 0), 25))[..., None]
hdr = cv2.GaussianBlur(hdr, (0, 0), 0.01) if False else hdr
cv2.fillPoly(hdr, [right], (0.55, 0.36, 0.20), cv2.LINE_AA)
cv2.fillPoly(hdr, [left], (0.38, 0.24, 0.13), cv2.LINE_AA)
cv2.fillPoly(hdr, [top], (0.72, 0.50, 0.30), cv2.LINE_AA)
# tape across the top seam and down the front
tape = (0.85, 0.75, 0.55)
cv2.fillPoly(hdr, [poly([(0.44, 0, 1), (0.56, 0, 1), (0.56, 1, 1), (0.44, 1, 1)])], tape, cv2.LINE_AA)
cv2.fillPoly(hdr, [poly([(0.44, 0, 0.55), (0.56, 0, 0.55), (0.56, 0, 1), (0.44, 0, 1)])], tape, cv2.LINE_AA)
# shipping label with little lines
lab = poly([(0.62, 0, 0.25), (0.92, 0, 0.25), (0.92, 0, 0.62), (0.62, 0, 0.62)])
cv2.fillPoly(hdr, [lab], (0.92, 0.92, 0.88), cv2.LINE_AA)
for k, ww in enumerate((0.8, 0.6, 0.7)):
    a = P(0.66, 0, 0.55 - k * 0.09); b = P(0.66 + 0.24 * ww, 0, 0.55 - k * 0.09)
    cv2.line(hdr, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), (0.3, 0.3, 0.32), 3, cv2.LINE_AA)
for e in (top, right, left):
    cv2.polylines(hdr, [e], True, (0.25, 0.15, 0.08), 2, cv2.LINE_AA)

# --- glow spilling from the seams + the light trail landing on it -------------------------
glow = np.zeros_like(hdr)
seam = poly([(0.5, 0, 1), (0.5, 1, 1)])
cv2.polylines(glow, [seam], False, (2.2, 1.6, 0.8), 6, cv2.LINE_AA)
tx, ty = P(0.5, 0.5, 1)
r, th = cv.polar(tx, ty)
glow += np.exp(-(r / 160) ** 1.5)[..., None] * np.array((0.9, 0.6, 0.25))
rays = (0.5 + 0.5 * np.cos(th * 14 + cv.fbm(2, 3) * 2)) ** 12 * np.exp(-r / 520) * (Y < ty + 40)
glow += rays[..., None] * np.array((1.0, 0.75, 0.4)) * 0.8

C = np.array([[1960, 980], [1450, 1450], [1250, 2350], [tx, ty - 10]], np.float32)
tt = np.linspace(0, 1, 1200)[:, None]
curve = ((1 - tt) ** 3) * C[0] + 3 * ((1 - tt) ** 2) * tt * C[1] + 3 * (1 - tt) * tt ** 2 * C[2] + tt ** 3 * C[3]
for i in range(len(curve) - 1):
    f = tt[i, 0]
    col = np.array((1.0, 0.75, 0.35)) * (0.45 + 1.0 * f)
    cv2.line(glow, tuple(curve[i].astype(int)), tuple(curve[i + 1].astype(int)), tuple(map(float, col)), int(4 + 9 * f), cv2.LINE_AA)
# speed lines and sparkles shed along the arc
for i in range(0, len(curve) - 40, 6):
    f = tt[i, 0]
    p = curve[i]; d = curve[i + 1] - curve[i]; d /= np.linalg.norm(d) + 1e-6
    n = np.array([-d[1], d[0]])
    off = rng.normal(0, 30 + 40 * f)
    q0 = p + n * off; q1 = q0 - d * rng.uniform(40, 160)
    cv2.line(glow, tuple(q0.astype(int)), tuple(q1.astype(int)), tuple(map(float, np.array((0.8, 0.85, 1.0)) * 0.25 * f)), 1, cv2.LINE_AA)
    if rng.random() < 0.5:
        sp = p + n * rng.normal(0, 50) - d * rng.uniform(0, 80)
        cv2.circle(glow, tuple(sp.astype(int)), int(rng.integers(1, 4)), (1.2, 1.0, 0.7), -1, cv2.LINE_AA)
hdr += glow + cv2.GaussianBlur(glow, (0, 0), 8) * 0.9 + cv2.GaussianBlur(glow, (0, 0), 35) * 0.5

# --- tone map -------------------------------------------------------------------------------
img = 1 - np.exp(-hdr * 1.6)
m = np.zeros((H, W), np.float32)
m[max(0, int(cy0) - 60):int(cy1) + 60, max(0, int(cx0) - 60):int(cx1) + 60] = 1
img *= (1 - 0.4 * cv2.GaussianBlur(m, (0, 0), 70))[..., None]
cv.save((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8), sys.argv[1] if len(sys.argv) > 1 else "art.png")
