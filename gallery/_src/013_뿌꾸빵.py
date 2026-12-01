"""WOW (뿌꾸빵): "바쁜 일주일을 보내고 주말 늦게 일어나 밖에 나가서 해를 봤을 때"

Visual: a soft late-morning sky, warm sun bursting through the leaves of a tree
(komorebi), drifting cotton clouds, golden bokeh and gentle light rays falling on
a sunlit grass bank — the slow, warm exhale of a weekend after a busy week.
"""
import os, sys
SKILL = os.environ.get("WOW_SKILL", "")
sys.path.insert(0, os.path.join(SKILL, "scripts"))
from wowlib import Canvas
import numpy as np, cv2

cv = Canvas(scale=0.5, seed=20261121 + 13)
rng = cv.rng
X, Y = cv.grid()
W, H = cv.W, cv.H
cx0, cy0, cx1, cy1 = cv.credits
sx, sy = 1640.0, 1900.0                     # the sun
r, th = cv.polar(sx, sy)

# --- sky: clear blue up high, warming into cream toward the sun ------------------------
v = np.clip(Y / H, 0, 1)[..., None]
img = np.array((0.30, 0.55, 0.88)) * (1 - v) + np.array((0.78, 0.86, 0.95)) * v
warm = np.exp(-(r / 700) ** 1.4)[..., None]
img = img * (1 - warm) + np.array((1.0, 0.90, 0.70)) * warm

# --- cotton clouds, lit warm on the sun side ------------------------------------------
c = cv.fbm(6, 3)
cl = np.clip((c - 0.52) / 0.2, 0, 1) ** 1.5 * np.clip(1 - Y / (H * 0.85), 0, 1)
cl = cv2.GaussianBlur(cl.astype(np.float32), (0, 0), 6)[..., None]
ccol = np.array((1.0, 1.0, 1.0)) * (0.85 + 0.15 * warm) + np.array((0.05, 0.0, -0.08)) * warm
img = img * (1 - 0.85 * cl) + ccol * 0.85 * cl

# --- sun glow + soft rays --------------------------------------------------------------
img += np.exp(-(r / 140) ** 2)[..., None] * np.array((1.0, 0.95, 0.85)) * 1.2
img += np.exp(-(r / 420) ** 1.2)[..., None] * np.array((1.0, 0.80, 0.50)) * 0.30
rays = (0.5 + 0.5 * np.cos(th * 14 + cv.fbm(3, 2) * 4)) ** 8 * np.exp(-r / 1300) * (r > 120)
img += rays[..., None] * np.array((1.0, 0.85, 0.55)) * 0.35

# --- grass bank at the bottom, sunlit tips ---------------------------------------------
gx = np.arange(W, dtype=np.float32)
ground = 2900 + 120 * np.sin(gx / 700 + 1.0) + 60 * np.sin(gx / 260)
gm = (Y > ground[None, :]).astype(np.float32)
gm = cv2.GaussianBlur(gm, (0, 0), 3)[..., None]
gcol = np.array((0.22, 0.42, 0.14)) * (1 - 0.5 * np.clip((Y - 2900) / 600, 0, 1))[..., None]
img = img * (1 - gm) + gcol * gm
for _ in range(2600):
    x = rng.uniform(0, W); y0 = np.interp(x, gx, ground) + rng.uniform(-10, 60)
    hgt = rng.uniform(40, 140); lean = rng.normal(0, 25)
    lit = np.exp(-abs(x - sx) / 900)
    col = tuple(float(a) for a in np.array((0.30, 0.52, 0.16)) * (0.7 + 0.6 * lit) + np.array((0.35, 0.25, 0.0)) * lit * rng.random())
    cv2.line(img, (int(x), int(y0)), (int(x + lean), int(y0 - hgt)), col, 2, cv2.LINE_AA)

# --- leaves of a tree reaching in from the top-right; backlit edges -------------------
leaf_layer = np.zeros((H, W), np.float32)
leaf_col = np.zeros((H, W, 3), np.float32)
P = np.array([[2300, 700], [2000, 1100], [1950, 1500], [1500, 1350]], np.float32)
tt = np.linspace(0, 1, 400)[:, None]
branch = ((1 - tt) ** 3) * P[0] + 3 * ((1 - tt) ** 2) * tt * P[1] + 3 * (1 - tt) * tt ** 2 * P[2] + tt ** 3 * P[3]
cv2.polylines(leaf_layer, [branch.astype(np.int32)], False, 1.0, 22, cv2.LINE_AA)
for _ in range(520):
    b = branch[rng.integers(0, len(branch))]
    x, y = b + rng.normal(0, 150, 2)
    a = rng.uniform(0, 180); L = rng.uniform(34, 70)
    m = np.zeros((H, W), np.float32)
    cv2.ellipse(m, (int(x), int(y)), (int(L), int(L * 0.42)), a, 0, 360, 1.0, -1, cv2.LINE_AA)
    leaf_layer = np.maximum(leaf_layer, m)
    g = rng.uniform(0.5, 1.0)
    leaf_col[m > 0.5] = np.array((0.10, 0.28, 0.08)) * g + np.array((0.25, 0.30, 0.0)) * rng.random() * 0.5
leaf_layer = cv2.GaussianBlur(leaf_layer, (0, 0), 1.2)
# translucent backlight: leaves near the sun glow yellow-green
back = np.exp(-(r / 700) ** 1.5)[..., None]
leaf_rgb = leaf_col + back * np.array((0.45, 0.55, 0.10))
edge = np.clip(leaf_layer - cv2.erode(leaf_layer, np.ones((5, 5), np.uint8)), 0, 1)[..., None]
img = img * (1 - leaf_layer[..., None]) + leaf_rgb * leaf_layer[..., None]
img += edge * back * np.array((1.0, 0.9, 0.5)) * 0.8

# --- golden bokeh + lens flare --------------------------------------------------------
bok = np.zeros((H, W, 3), np.float32)
for _ in range(70):
    ang = rng.uniform(0, 2 * np.pi); d = rng.uniform(150, 900)
    x, y = sx + np.cos(ang) * d, sy + np.sin(ang) * d * 1.2
    rad = int(rng.uniform(14, 48))
    col = np.array((1.0, 0.85, 0.5)) * rng.uniform(0.08, 0.22) * np.exp(-d / 900)
    cv2.circle(bok, (int(x), int(y)), rad, tuple(map(float, col)), -1, cv2.LINE_AA)
    cv2.circle(bok, (int(x), int(y)), rad, tuple(map(float, col * 1.6)), 2, cv2.LINE_AA)
dx, dy = 1950 - sx, 3000 - sy
for t, rad, col in [(0.35, 30, (0.25, 0.9, 0.6)), (0.6, 60, (1.0, 0.7, 0.4)), (0.8, 22, (0.6, 0.6, 1.0)), (1.0, 90, (1.0, 0.5, 0.5))]:
    cv2.circle(bok, (int(sx + dx * t), int(sy + dy * t)), rad, tuple(c * 0.12 for c in col), -1, cv2.LINE_AA)
img += cv2.GaussianBlur(bok, (0, 0), 2)

# a few floating motes of light in the air
mot = cv.stars(np.zeros_like(img), n=500, color=(1.0, 0.95, 0.8), max_bright=0.6,
               where=np.exp(-(r / 800) ** 2) + 0.01)
img += mot * 0.6

# gentle highlight roll-off (display space)
img = 1 - np.exp(-img * 1.25)
img = np.clip(img / (1 - np.exp(-1.25)), 0, 1)

# keep the credits column readable
m = np.zeros((H, W), np.float32)
m[max(0, int(cy0) - 60):int(cy1) + 60, max(0, int(cx0) - 60):int(cx1) + 60] = 1
img *= (1 - 0.62 * cv2.GaussianBlur(m, (0, 0), 70))[..., None]
cv.save((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8), sys.argv[1] if len(sys.argv) > 1 else "art.png")
