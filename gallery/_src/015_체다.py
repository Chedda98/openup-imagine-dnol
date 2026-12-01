"""WOW (체다): "AI 컨퍼런스에 왔지만 본질을 찾아가는 사람들을 보면서 와우했어요!"

Visual: the outer field is a dense, noisy storm of AI signal — flickering code
fragments, cyan/magenta data dashes, buzzwords-as-texture. Through it, hundreds of
small warm lights (people) trace their own paths inward; as they near the centre
the noise falls quiet and everything resolves into one simple, clear circle of
light — the essence they were walking toward.
"""
import os, sys
SKILL = os.environ.get("WOW_SKILL", "")
sys.path.insert(0, os.path.join(SKILL, "scripts"))
from wowlib import Canvas
import numpy as np, cv2

cv = Canvas(scale=0.5, seed=20261121 + 15)
rng = cv.rng
X, Y = cv.grid()
W, H = cv.W, cv.H
cx0, cy0, cx1, cy1 = cv.credits
fx, fy = 1640.0, 2330.0
r, th = cv.polar(fx, fy)
calm = np.clip((r - 260) / 700, 0, 1)            # 0 near the essence, 1 out in the noise

# --- background -------------------------------------------------------------------------
hdr = cv.colorize(cv.fbm(4, 2), [(0, (0.004, 0.006, 0.02)), (1, (0.02, 0.02, 0.06))])

# --- the noise: flickering data fragments, thicker the farther from the centre ---------
noise = np.zeros_like(hdr)
COLS = [(0.10, 0.75, 1.0), (0.85, 0.20, 0.90), (0.35, 0.40, 1.0), (0.15, 1.0, 0.70)]
for _ in range(9000):
    x, y = rng.uniform(0, W), rng.uniform(0, H)
    rr = np.hypot(x - fx, y - fy)
    p = np.clip((rr - 300) / 800, 0, 1)
    if rng.random() > p or cv.mask[int(y), int(x)] < 0.1:
        continue
    if cx0 - 50 < x < cx1 + 50 and cy0 - 50 < y < cy1 + 50:
        continue
    col = np.array(COLS[rng.integers(len(COLS))]) * rng.uniform(0.08, 0.38)
    if rng.random() < 0.7:                     # code dashes in a line, like text glyphs
        n = rng.integers(2, 7); xx = x
        for _ in range(n):
            w = rng.integers(6, 26)
            cv2.rectangle(noise, (int(xx), int(y)), (int(xx + w), int(y + 5)), tuple(map(float, col)), -1)
            xx += w + rng.integers(4, 10)
    else:                                       # tiny bracket / node marks
        cv2.circle(noise, (int(x), int(y)), int(rng.integers(3, 8)), tuple(map(float, col)), 1, cv2.LINE_AA)
# a few jagged signal lines crossing the storm
for _ in range(40):
    x, y = rng.uniform(0, W), rng.uniform(0, H)
    pts = [(x, y)]
    for _ in range(14):
        x += rng.normal(0, 60); y += rng.choice([-1, 1]) * rng.uniform(10, 70)
        pts.append((x, y))
    col = np.array(COLS[rng.integers(len(COLS))]) * 0.25
    cv2.polylines(noise, [np.array(pts, np.int32)], False, tuple(map(float, col)), 1, cv2.LINE_AA)
noise *= calm[..., None] ** 1.5
hdr += noise + cv2.GaussianBlur(noise, (0, 0), 6) * 0.6

# --- the people: warm lights walking their own winding paths inward --------------------
inward = th + np.pi + 0.35 + (cv.fbm(3, 3) - 0.5) * 1.6 * calm
seeds = np.clip((r - 700) / 600, 0, 1) * cv.mask + 1e-6
warm = cv.colorize(cv.fbm(2, 3), [(0, (1.0, 0.65, 0.30)), (0.5, (1.0, 0.82, 0.50)), (1, (1.0, 0.92, 0.75))])
trails = cv.flow_particles(np.zeros_like(hdr), inward, n=1400, steps=1100, step=1.6,
                           color_field=warm, intensity=0.10, seed_where=seeds)
trails *= np.clip(r / 300, 0, 1)[..., None] ** 2            # each path dissolves into the light
hdr += trails
# the walkers themselves: small bright heads of light along the paths
for _ in range(260):
    a = rng.uniform(0, 2 * np.pi); d = rng.uniform(380, 1500)
    x, y = fx + np.cos(a) * d, fy + np.sin(a) * d
    if not (0 <= x < W and 0 <= y < H) or cv.mask[int(y), int(x)] < 0.2:
        continue
    if cx0 - 50 < x < cx1 + 50 and cy0 - 50 < y < cy1 + 50:
        continue
    cv2.circle(hdr, (int(x), int(y)), int(rng.integers(3, 6)), (1.6, 1.15, 0.6), -1, cv2.LINE_AA)

# --- the essence: calm clearing, one clean circle of light -----------------------------
hdr *= (0.35 + 0.65 * np.clip(r / 420, 0, 1) ** 0.7)[..., None]       # quiet zone
hdr = cv.glow_blob(hdr, fx, fy, 420, (0.25, 0.20, 0.14), power=1.6)
hdr += np.exp(-(r / 110) ** 2)[..., None] * np.array((2.4, 2.2, 1.9))
ring = np.exp(-((r - 230) / 4) ** 2)[..., None] * np.array((1.4, 1.3, 1.1))
ring2 = np.exp(-((r - 340) / 2.5) ** 2)[..., None] * np.array((0.35, 0.32, 0.28))
hdr += ring + ring2

# --- tone map (display) -------------------------------------------------------------------
hdr = hdr + 0.4 * cv2.GaussianBlur(hdr, (0, 0), 14) + 0.25 * cv2.GaussianBlur(hdr, (0, 0), 60)
img = 1 - np.exp(-hdr * 1.8)
m = np.zeros((H, W), np.float32)
m[max(0, int(cy0) - 60):int(cy1) + 60, max(0, int(cx0) - 60):int(cx1) + 60] = 1
img *= (1 - 0.4 * cv2.GaussianBlur(m, (0, 0), 70))[..., None]
cv.save((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8), sys.argv[1] if len(sys.argv) > 1 else "art.png")
