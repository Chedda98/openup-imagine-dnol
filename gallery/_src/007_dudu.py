"""WOW (dudu): "처음으로 무언가를 만들어서 팔고 돈을 번 순간."

Visual: a deep emerald ground with a faint chart grid; a glowing line that wanders
low for a long time, then shoots up — the first sale — with a soft gradient fill
beneath it. At the peak, a golden burst: radial light streaks, tumbling 3D gold
coins of different sizes and tilts, and confetti-like sparks.
"""
import os, sys
SKILL = os.environ.get("WOW_SKILL", "")
sys.path.insert(0, os.path.join(SKILL, "scripts"))
from wowlib import Canvas
import numpy as np, cv2

cv = Canvas(scale=0.5, seed=20261121 + 7)
rng = cv.rng
X, Y = cv.grid()
W, H = cv.W, cv.H
cx0, cy0, cx1, cy1 = cv.credits
peak = np.array([1700.0, 1900.0])

# --- emerald ground + chart grid -----------------------------------------------------------
hdr = cv.colorize(cv.fbm(3, 2), [(0, (0.0, 0.02, 0.018)), (1, (0.005, 0.05, 0.04))])
hdr = cv.glow_blob(hdr, *peak, 800, (0.01, 0.06, 0.04), power=1.3)
grid = np.zeros((H, W), np.float32)
for gx in range(0, W, 120):
    cv2.line(grid, (gx, 0), (gx, H), 1.0, 1, cv2.LINE_AA)
for gy in range(0, H, 120):
    cv2.line(grid, (0, gy), (W, gy), 1.0, 1, cv2.LINE_AA)
hdr += grid[..., None] * np.array((0.02, 0.08, 0.06), np.float32)

# --- the line: long flat wander, then the jump -------------------------------------------
xs = np.linspace(250, peak[0], 400)
u = (xs - xs[0]) / (xs[-1] - xs[0])
base = 3250 - 260 * u                                           # slow creep upward
wander = np.cumsum(rng.normal(0, 6, len(xs))); wander -= np.linspace(0, wander[-1], len(xs))
jump = (np.clip((u - 0.78) / 0.22, 0, 1) ** 2.2) * (3250 - 260 - peak[1])
ys = base + wander - jump
ys[-1] = peak[1]
pts = np.stack([xs, ys], 1).astype(np.int32)

fill = np.zeros((H, W), np.uint8)
poly = np.vstack([pts, [[int(peak[0]), H], [int(xs[0]), H]]])
cv2.fillPoly(fill, [poly], 1)
fill_f = fill.astype(np.float32) * np.clip(1 - (Y - np.interp(X, xs, ys)) / 900, 0, 1) ** 1.5
hdr += fill_f[..., None] * np.array((0.03, 0.20, 0.13), np.float32) * 0.5

line = np.zeros((H, W), np.float32)
cv2.polylines(line, [pts], False, 1.0, 6, cv2.LINE_AA)
line = line + cv2.GaussianBlur(line, (0, 0), 6) * 0.8 + cv2.GaussianBlur(line, (0, 0), 24) * 0.5
glow_col = cv.colorize(np.clip((3250 - Y) / (3250 - peak[1]), 0, 1),
                       [(0, (0.2, 1.0, 0.7)), (0.7, (0.6, 1.0, 0.6)), (1, (1.0, 0.85, 0.35))])
hdr += line[..., None] * glow_col * 0.9
for i in range(0, len(pts) - 1, 50):                            # data points
    cv2.circle(hdr, tuple(map(int, pts[i])), 7, (0.4, 1.4, 1.0), -1, cv2.LINE_AA)

# --- the golden burst at the peak ---------------------------------------------------------
r, th = cv.polar(*peak)
hdr = cv.glow_blob(hdr, *peak, 60, (5.0, 4.0, 2.0), power=2)
hdr = cv.glow_blob(hdr, *peak, 300, (0.5, 0.32, 0.06), power=1.5)
field = th + (cv.fbm(3, 3) - 0.5) * 0.4
gold = cv.colorize(cv.fbm(3, 2), [(0, (1.0, 0.55, 0.1)), (0.6, (1.0, 0.8, 0.3)), (1, (1.0, 0.95, 0.7))])
hdr = cv.flow_particles(hdr, field, n=6000, steps=380, step=2.0, color_field=gold, intensity=0.03,
                        seed_where=np.exp(-(r / 120) ** 2) + 1e-7, speed_field=0.6 + np.clip(r / 1200, 0, 1.5))


# --- tumbling gold coins ------------------------------------------------------------------
def coin(img, x, y, R, tilt, rot):
    b = max(2, int(R * abs(np.cos(tilt))))
    thick = max(2, int(R * 0.16 * abs(np.sin(tilt)) + 2))
    dark = (0.30, 0.13, 0.01)
    for t_ in range(thick, 0, -1):                             # edge / thickness
        cv2.ellipse(img, (int(x), int(y + t_)), (int(R), b), rot, 0, 360, dark, -1, cv2.LINE_AA)
    # face with a soft diagonal shading
    x0, x1 = int(max(0, x - R - 2)), int(min(W, x + R + 3)); y0, y1 = int(max(0, y - R - 2)), int(min(H, y + R + 3))
    if x1 <= x0 or y1 <= y0:
        return
    m = np.zeros((y1 - y0, x1 - x0), np.float32)
    cv2.ellipse(m, (int(x - x0), int(y - y0)), (int(R), b), rot, 0, 360, 1.0, -1, cv2.LINE_AA)
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    s = np.clip(0.55 + ((x - xx) + (y - yy)) / (2.2 * R), 0.2, 1.3)
    face = np.stack([0.95 * s, 0.50 * s, 0.07 * s], -1)
    patch = img[y0:y1, x0:x1]
    patch[:] = patch * (1 - m[..., None]) + face * m[..., None]
    cv2.ellipse(img, (int(x), int(y)), (int(R * 0.72), max(1, int(b * 0.72))), rot, 0, 360,
                (0.55, 0.26, 0.02), max(1, int(R * 0.07)), cv2.LINE_AA)    # inner ring
    cv2.ellipse(img, (int(x - R * 0.25), int(y - b * 0.3)), (max(1, int(R * 0.35)), max(1, int(b * 0.12))), rot,
                200, 320, (2.2, 1.8, 1.0), max(1, int(R * 0.05)), cv2.LINE_AA)  # glint


coins = []
for _ in range(110):
    a = rng.uniform(-np.pi * 0.95, np.pi * 0.35)               # mostly up and outward from the peak
    d = rng.uniform(90, 900) ** 1.0
    x, y = peak[0] + np.cos(a) * d * 1.1, peak[1] + np.sin(a) * d
    if cx0 - 70 < x < cx1 + 70 and cy0 < y < cy1:
        continue
    if cv.mask[int(np.clip(y, 0, H - 1)), int(np.clip(x, 0, W - 1))] < 0.3:
        continue
    R = rng.uniform(22, 70) * (1.2 - d / 1200)
    if any(np.hypot(x - c[1], y - c[2]) < (R + c[3]) * 0.9 for c in coins):
        continue
    coins.append((d, x, y, R))
    if len(coins) >= 30:
        break
for d, x, y, R in sorted(coins, key=lambda c: -c[0]):
    coin(hdr, x, y, R, rng.uniform(0, 1.35), rng.uniform(-40, 40))

# confetti sparks
hdr = cv.stars(hdr, n=2500, color=(1.0, 0.85, 0.45), max_bright=1.4, where=np.exp(-(r / 700) ** 2) + 0.01)
for _ in range(90):
    a = rng.uniform(0, 2 * np.pi); d = rng.uniform(150, 900)
    x, y = peak[0] + np.cos(a) * d, peak[1] + np.sin(a) * d
    if cx0 - 50 < x < cx1 + 50:
        continue
    col = [(0.3, 1.4, 1.0), (1.5, 1.1, 0.3), (1.4, 0.5, 0.5), (1.2, 1.2, 1.2)][rng.integers(4)]
    L = rng.uniform(6, 16); ang = rng.uniform(0, np.pi)
    cv2.line(hdr, (int(x - L * np.cos(ang)), int(y - L * np.sin(ang))),
             (int(x + L * np.cos(ang)), int(y + L * np.sin(ang))), col, 4, cv2.LINE_AA)

img = cv.finish(hdr, exposure=1.0, bloom=True, calm_credits=0.35).astype(np.float32) / 255
img = (np.clip((img - 0.06) / 0.94, 0, 1) * 255 + 0.5).astype(np.uint8)
cv.save(img, sys.argv[1] if len(sys.argv) > 1 else "art.png")
