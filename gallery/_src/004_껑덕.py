"""WOW (껑덕): "미야자키 여행, 비가 온 직후 해변에서 서핑했던 날.
짙고 고운 모래의 긴 해안선에 안개가 껴서 몽환적이었고, 그때 서핑한 게 가장 wow."

Visual: a wide grey-teal sea after rain; a long dark-sand shoreline in the lower
right receding into thick sea fog; soft rolling foam bands; wet sand mirroring the
pale sky; a faint warm sun diffused through the mist; one surfer on a wave crest.
"""
import os, sys
SKILL = os.environ.get("WOW_SKILL", "")
sys.path.insert(0, os.path.join(SKILL, "scripts"))
from wowlib import Canvas
import numpy as np, cv2

cv = Canvas(scale=0.5, seed=20261121 + 4)
rng = cv.rng
X, Y = cv.grid()
W, H = cv.W, cv.H
fx, fy = cv.focus
hz = fy - 560                                     # horizon, lost in fog


def shore_row(x):
    """y of the waterline: low on the left, rising toward the horizon on the right."""
    return 2050 + (2264 - x) * 1.037


# --- sky / fog backdrop ----------------------------------------------------------
sky_t = np.clip((hz - Y) / 1300, 0, 1)
hdr = cv.colorize(sky_t, [(0, (0.34, 0.38, 0.39)), (0.4, (0.18, 0.22, 0.24)), (1, (0.05, 0.07, 0.09))])
sun_x, sun_y = fx - 260, hz - 220
hdr = cv.glow_blob(hdr, sun_x, sun_y, 560, (0.36, 0.25, 0.12), power=1.4)
hdr = cv.glow_blob(hdr, sun_x, sun_y, 80, (0.50, 0.42, 0.28), power=2.0)

# --- sea -----------------------------------------------------------------------
wob = (cv.fbm(3, 3) - 0.5) * 70
shore = shore_row(X) + wob
sea = (Y > hz) & (Y < shore)
depth = np.clip((Y - hz) / (H - hz), 0, 1)               # 0 horizon, 1 near the viewer
sea_col = cv.colorize(depth, [(0, (0.30, 0.36, 0.37)), (0.3, (0.11, 0.19, 0.21)),
                              (1, (0.025, 0.06, 0.075))])
sea_col *= (0.8 + 0.4 * cv.fbm(5, 6))[..., None]
glit = np.exp(-((X - sun_x) / (110 + 420 * depth)) ** 2) * np.exp(-depth * 2.2)
sea_col += glit[..., None] * np.array((0.40, 0.31, 0.18)) * (0.4 + 1.0 * cv.fbm(4, 24))[..., None]
hdr = np.where(sea[..., None], sea_col, hdr)

# --- rolling foam bands, parallel to the shore ------------------------------------
foam = np.zeros((H, W), np.float32)
lace = np.clip(cv.fbm(5, 40) * 2.2 - 0.75, 0, 1)          # lacy, bubbly whitewater
lace2 = np.clip(cv.fbm(4, 12) * 1.8 - 0.4, 0, 1)          # where crests are breaking
wav = cv.fbm(2, 3) - 0.5
for k in range(8):
    t = 1 - k / 8                                          # 1 = breaking at the shore
    off = (1 - t) ** 1.4 * 1150 + 50
    line = shore_row(X) - off + np.sin(X / (200 + 160 * t) + k * 1.3) * (10 + 22 * t) + wav * 90
    d = Y - line                                           # >0 shoreward of the crest
    w = 6 + 30 * t
    crest = np.exp(-(np.clip(d, 0, None) / (w * 0.5)) ** 2) * np.exp(-(np.clip(-d, 0, None) / (w * 2.5)) ** 2)
    trail = np.exp(-(np.clip(-d, 0, None) / (w * 6)) ** 1.5) * (d < 0) * 0.35   # foam left behind
    foam += (crest * (0.35 + 0.9 * lace) * (0.4 + 0.8 * lace2) + trail * lace) * (0.5 + 0.7 * t)
foam = foam + cv2.GaussianBlur(foam, (0, 0), 12) * 0.25
foam *= ((Y < shore + 30) & (Y > hz)).astype(np.float32)
hdr += foam[..., None] * np.array((0.80, 0.86, 0.86), np.float32) * (0.35 + 0.65 * depth)[..., None]

# --- dark fine sand + wet mirror band ----------------------------------------------
sand = Y >= shore
sand_col = cv.colorize(cv.fbm(4, 4), [(0, (0.025, 0.022, 0.02)), (1, (0.07, 0.06, 0.052))])
sand_col *= (0.8 + 0.4 * cv.fbm(5, 70))[..., None]
wet = np.exp(-np.clip(Y - shore, 0, None) / 110)
mirror = cv.colorize(depth, [(0, (0.34, 0.38, 0.39)), (1, (0.16, 0.20, 0.22))])
sand_col = sand_col * (1 - 0.7 * wet[..., None]) + mirror * 0.7 * wet[..., None]
hdr = np.where(sand[..., None], sand_col, hdr)
hdr = cv.stars(hdr, n=5000, color=(0.5, 0.5, 0.45), max_bright=0.4, where=sand.astype(np.float32) + 1e-6)

# --- the surfer on a crest ---------------------------------------------------------
sx = 1500
sy = shore_row(sx) - 440
crest = np.zeros((H, W), np.float32)
cv2.ellipse(crest, (int(sx + 40), int(sy + 60)), (520, 55), -46, 180, 360, 1.0, 16, cv2.LINE_AA)
crest = cv2.GaussianBlur(crest, (0, 0), 5) * (0.6 + 0.8 * cv.fbm(4, 20)) + cv2.GaussianBlur(crest, (0, 0), 24) * 0.6
hdr += crest[..., None] * np.array((0.75, 0.82, 0.82), np.float32)
ink, sc = (0.015, 0.02, 0.025), 2.8
cv2.ellipse(hdr, (int(sx), int(sy + 18 * sc)), (int(46 * sc), int(7 * sc)), -40, 0, 360, ink, -1, cv2.LINE_AA)
body = np.array([[sx - 10 * sc, sy + 14 * sc], [sx - 2 * sc, sy - 22 * sc],
                 [sx + 6 * sc, sy - 22 * sc], [sx + 14 * sc, sy + 14 * sc]], np.int32)
cv2.fillPoly(hdr, [body], ink, cv2.LINE_AA)
cv2.line(hdr, (int(sx - 2 * sc), int(sy - 14 * sc)), (int(sx - 32 * sc), int(sy - 2 * sc)), ink, 11, cv2.LINE_AA)
cv2.line(hdr, (int(sx + 6 * sc), int(sy - 14 * sc)), (int(sx + 34 * sc), int(sy - 24 * sc)), ink, 11, cv2.LINE_AA)
cv2.circle(hdr, (int(sx + 2 * sc), int(sy - 32 * sc)), int(9 * sc), ink, -1, cv2.LINE_AA)
hdr = cv.stars(hdr, n=1400, color=(0.9, 0.95, 0.95), max_bright=1.2,
               where=np.exp(-(((X - sx - 130) / 110) ** 2 + ((Y - sy + 80) / 100) ** 2)) + 1e-9)

# --- sea fog: thick at the horizon, drifting in soft banks ----------------------------
f1, f2 = cv.fbm(4, 2), cv.fbm(5, 4)
band = np.exp(-((Y - hz) / 480) ** 2)
fog = np.clip(band * (0.25 + 0.55 * f1) + 0.10 * f2 * (1 - depth), 0, 0.8)
fog_col = np.array((0.30, 0.34, 0.35), np.float32)
hdr = hdr * (1 - fog[..., None]) + fog_col * fog[..., None]
hdr = cv.stars(hdr, n=1500, color=(0.7, 0.75, 0.75), max_bright=0.4, where=band + 0.05)

img = cv.finish(hdr, exposure=1.0, bloom=True, calm_credits=0.2).astype(np.float32) / 255
img = np.clip((img - 0.05) / 0.95, 0, 1)
cv.save((img * 255 + 0.5).astype(np.uint8), sys.argv[1] if len(sys.argv) > 1 else "art.png")
