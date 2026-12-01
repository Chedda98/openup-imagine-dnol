"""WOW (지뇨림): "바다여행을 가서 밤에 해변을 산책하는데, 보름달 달빛이 밝아서
밤바다의 윤슬을 본 순간."

Visual: deep indigo night; a bright full moon with a soft halo; a long glittering
path of moonlight (윤슬) on the dark sea, made of thousands of tiny horizontal
glints that widen toward the viewer; a moonlit strip of sand at the bottom with
a quiet line of footprints from the night walk.
"""
import os, sys
SKILL = os.environ.get("WOW_SKILL", "")
sys.path.insert(0, os.path.join(SKILL, "scripts"))
from wowlib import Canvas
import numpy as np, cv2

cv = Canvas(scale=0.5, seed=20261121 + 5)
rng = cv.rng
X, Y = cv.grid()
W, H = cv.W, cv.H
cx0, cy0, cx1, cy1 = cv.credits
hz = 1980                                         # horizon
mx, my, mr = 1720, 1430, 105                      # the full moon


def sand_row(x):                                   # beach edge near the viewer (bottom right)
    return 3080 + (x - 1200) * -0.18


# --- night sky ----------------------------------------------------------------------
hdr = cv.colorize(np.clip((hz - Y) / 1600, 0, 1),
                  [(0, (0.012, 0.018, 0.045)), (0.5, (0.004, 0.006, 0.018)), (1, (0.0, 0.001, 0.006))])
hdr = cv.glow_blob(hdr, mx, my, 520, (0.015, 0.022, 0.05), power=1.3)   # moon haze
hdr = cv.glow_blob(hdr, mx, my, 190, (0.10, 0.11, 0.15), power=1.8)
hdr = cv.stars(hdr, n=2200, color=(0.8, 0.85, 1.0), max_bright=1.1,
               where=(Y < hz - 40).astype(np.float32) * (0.2 + np.clip(np.hypot(X - mx, Y - my) / 900, 0, 1)) + 1e-6)

# the moon: a disc with soft limb darkening and faint maria
d = np.hypot(X - mx, Y - my) / mr
disc = np.clip((1 - d) * mr * 0.6, 0, 1)
limb = np.sqrt(np.clip(1 - d * d, 0, 1)) ** 0.35
maria = 1 - 0.13 * np.clip(cv.fbm(4, 18) * 2 - 0.7, 0, 1)
hdr = hdr * (1 - disc[..., None]) + (disc * limb * maria)[..., None] * np.array((2.6, 2.55, 2.3), np.float32)

# --- night sea -------------------------------------------------------------------
sea = (Y >= hz)
depth = np.clip((Y - hz) / (H - hz), 0, 1)
sea_col = cv.colorize(depth, [(0, (0.03, 0.05, 0.10)), (0.4, (0.012, 0.022, 0.05)), (1, (0.004, 0.008, 0.02))])
ripple = cv.fbm(4, 3)
sea_col *= (0.75 + 0.5 * ripple)[..., None]
hdr = np.where(sea[..., None], sea_col, hdr)
# faint horizon line of light
hdr += (np.exp(-((Y - hz) / 6) ** 2) * np.exp(-((X - mx) / 700) ** 2))[..., None] * np.array((0.25, 0.27, 0.32))

# --- 윤슬: the glittering moon path ------------------------------------------------------
glints = np.zeros((H, W), np.float32)
n = 9000
gy = hz + (rng.random(n) ** 1.6) * (sand_row(mx) - hz)         # denser near the horizon
t = (gy - hz) / (H - hz)
sigma = 35 + t * 520
gx = mx + rng.normal(0, 1, n) * sigma + np.sin(gy / 37) * 10
bright = np.exp(-((gx - mx) / (sigma * 1.1)) ** 2) * (0.35 + rng.random(n) ** 3 * 1.6)
for x, y, tt, b in zip(gx, gy, t, bright):
    if not (0 <= x < W and 0 <= y < H):
        continue
    L = int(2 + tt * 26 * (0.4 + rng.random()))
    hgt = max(1, int(1 + tt * 3 * rng.random()))
    cv2.ellipse(glints, (int(x), int(y)), (L, hgt), 0, 0, 360, float(b), -1, cv2.LINE_AA)
# a few twinkling star-glints on the brightest crests
for i in np.argsort(-bright)[:40]:
    x, y, s = gx[i], gy[i], 10 + t[i] * 55
    for a, k in ((0, 1.0), (np.pi / 2, 0.6)):
        dx, dy = np.cos(a) * s * k, np.sin(a) * s * k
        cv2.line(glints, (int(x - dx), int(y - dy)), (int(x + dx), int(y + dy)), 0.8, 1, cv2.LINE_AA)
glints = cv2.GaussianBlur(glints, (0, 0), 0.8) + cv2.GaussianBlur(glints, (0, 0), 6) * 0.35
hdr += glints[..., None] * np.array((1.25, 1.25, 1.15), np.float32)
# scattered faint sparkles across the whole sea
hdr = cv.stars(hdr, n=2500, color=(0.7, 0.75, 0.9), max_bright=0.6,
               where=sea.astype(np.float32) * np.exp(-((X - mx) / 900) ** 2) + 1e-6)

# --- moonlit sand + gentle foam + footprints ------------------------------------------
edge = sand_row(X) + (cv.fbm(3, 4) - 0.5) * 50
beach = Y >= edge
sand_col = cv.colorize(cv.fbm(4, 5), [(0, (0.03, 0.03, 0.045)), (1, (0.075, 0.075, 0.09))])
sand_col *= (0.85 + 0.3 * cv.fbm(5, 80))[..., None]
wet = np.exp(-np.clip(Y - edge, 0, None) / 60)
sand_col += (wet * np.exp(-((X - mx) / 500) ** 2))[..., None] * np.array((0.18, 0.19, 0.24))   # moon on wet sand
hdr = np.where(beach[..., None], sand_col, hdr)
foam = np.exp(-((Y - edge + 6) / 7) ** 2) * (0.4 + 0.8 * np.clip(cv.fbm(4, 30) * 2 - 0.5, 0, 1))
hdr += foam[..., None] * np.array((0.55, 0.58, 0.68), np.float32)

fp = np.zeros((H, W), np.float32)                  # footprints wandering along the shore
for i in range(16):
    px = 1080 + i * 72
    py = sand_row(px) + 150 + np.sin(i * 0.6) * 25 + (14 if i % 2 else -14)
    if not (0 <= px < W and py < H - 10):
        continue
    cv2.ellipse(fp, (int(px), int(py)), (15, 8), -10, 0, 360, 1.0, -1, cv2.LINE_AA)
    cv2.circle(fp, (int(px + 18), int(py - 2)), 6, 1.0, -1, cv2.LINE_AA)
fp = cv2.GaussianBlur(fp, (0, 0), 2)
hdr *= (1 - 0.55 * fp)[..., None]

img = cv.finish(hdr, exposure=1.0, bloom=True, calm_credits=0.2).astype(np.float32) / 255
img = np.clip((img - 0.07) / 0.93, 0, 1) ** 1.1             # deeper night, keep the silver
img = (img * 255 + 0.5).astype(np.uint8)
cv.save(img, sys.argv[1] if len(sys.argv) > 1 else "art.png")
