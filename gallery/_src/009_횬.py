"""WOW (횬): "이탈리아 북부의 광대한 자연환경을 보았을 때."

Visual: a vast northern-Italian alpine panorama at golden hour — a hazy far range,
then towering jagged pale-limestone peaks lit pink and orange on their sunward
faces (alpenglow) with cool blue shadows and vertical cliff striations; dark
forested slopes, a sunlit green meadow, and a still turquoise lake mirroring it all.
"""
import os, sys
SKILL = os.environ.get("WOW_SKILL", "")
sys.path.insert(0, os.path.join(SKILL, "scripts"))
from wowlib import Canvas
import numpy as np, cv2

cv = Canvas(scale=0.5, seed=20261121 + 9)
rng = cv.rng
X, Y = cv.grid()
W, H = cv.W, cv.H
xs = np.arange(W, dtype=np.float32)


def noise1d(octaves, base, persistence=0.55):
    out, amp, tot = np.zeros(W, np.float32), 1.0, 0.0
    for o in range(octaves):
        n = base * 2 ** o
        g = rng.random(n + 1).astype(np.float32)
        out += amp * np.interp(xs, np.linspace(0, W, n + 1), g)
        tot += amp; amp *= persistence
    return out / tot


def ridge(base, amp, octaves=7, b=3, spiky=False):
    n = noise1d(octaves, b)
    if spiky:   # a few big massifs (low freq) carrying sharp secondary towers (mid freq)
        massif = noise1d(3, 2)
        towers = (1 - np.abs(noise1d(4, 6, 0.5) * 2 - 1)) ** 2.5
        n = massif * 0.55 + towers * 0.35 * (0.4 + massif) + noise1d(5, 30, 0.45) * 0.06
    return base - amp * n


def streaks(cols=260, rows=6):
    g = rng.random((rows, cols)).astype(np.float32)
    return cv2.resize(g, (W, H), interpolation=cv2.INTER_CUBIC)


# --- sky: deep blue to warm peach at the horizon ---------------------------------------
img = cv.colorize(np.clip((2300 - Y) / 2000, 0, 1),
                  [(0, (1.00, 0.78, 0.58)), (0.2, (0.95, 0.66, 0.60)), (0.45, (0.55, 0.60, 0.80)),
                   (1, (0.16, 0.26, 0.52))])
cl = np.clip(cv.fbm(5, 3) * 2.2 - 1.2, 0, 1) * np.exp(-((Y - 1250) / 380) ** 2)
img = img * (1 - 0.6 * cl[..., None]) + np.array((1.0, 0.82, 0.78)) * 0.6 * cl[..., None]


def paint_layer(img, top, color_fn):
    m = (Y >= top[None, :]).astype(np.float32)
    m = cv2.GaussianBlur(m, (0, 0), 0.8)
    return img * (1 - m[..., None]) + color_fn() * m[..., None]


# --- far range: hazy lavender ---------------------------------------------------------
far_top = ridge(2300, 1000, b=3)
img = paint_layer(img, far_top, lambda: np.broadcast_to(np.array((0.62, 0.62, 0.80), np.float32), (H, W, 3)) *
                  (0.92 + 0.12 * cv.fbm(4, 10))[..., None])

# --- the dolomites: jagged pale limestone towers -----------------------------------------
dol_top = ridge(2500, 1500, spiky=True)
slope = np.gradient(cv2.GaussianBlur(dol_top[None, :], (0, 0), 6)[0])
sil = np.clip(0.5 - slope * 0.5, 0.15, 0.9)[None, :]
sil = cv2.GaussianBlur(np.repeat(sil, 8, 0), (0, 0), 12)[:1]
# rocky facets: hillshade a ridged 2D noise height field, light from the upper left
rh = 1 - np.abs(cv.fbm(6, 5) * 2 - 1)
rh = cv2.GaussianBlur(rh, (0, 0), 2)
gx = cv2.Sobel(rh, cv2.CV_32F, 1, 0, ksize=5); gy = cv2.Sobel(rh, cv2.CV_32F, 0, 1, ksize=5)
hs = np.clip(0.55 - (gx * 0.9 + gy * 0.4) * 6, 0, 1)
lit = np.clip(sil * 0.55 + hs * 0.6, 0, 1)                     # faces turned to the setting sun (left)
cliff = cv.fbm(5, 30)
height = np.clip((Y - dol_top[None, :]) / 1300, 0, 1)                 # 0 at summit -> 1 at the base


def dolomite_col():
    rock_lit = np.array((1.00, 0.70, 0.58), np.float32)               # alpenglow pink-orange
    rock_sh = np.array((0.42, 0.44, 0.62), np.float32)                # cool blue shadow
    c = rock_sh + (rock_lit - rock_sh) * lit[..., None] * (1 - 0.55 * height[..., None])
    c *= (0.85 + 0.2 * cliff)[..., None]
    snow = np.clip((0.12 - height) / 0.12, 0, 1)[..., None] * (rh > 0.75)[..., None] * 0.5   # snow on the summits
    c = c * (1 - snow) + np.array((1.0, 0.86, 0.84)) * snow                             # vertical cliff striations
    scree = np.clip((height - 0.55) / 0.45, 0, 1)[..., None]          # grey scree toward the base
    return c * (1 - scree) + np.array((0.45, 0.43, 0.48)) * scree


img = paint_layer(img, dol_top, dolomite_col)

# --- forested slopes --------------------------------------------------------------------
for_top = ridge(2720, 330, b=4)


def forest_col():
    t = cv.colorize(cv.fbm(5, 40), [(0, (0.03, 0.10, 0.06)), (1, (0.09, 0.22, 0.12))])
    spires = np.clip(streaks(cols=700, rows=3) * 2 - 0.8, 0, 1)        # conifer texture
    return t * (0.7 + 0.5 * spires)[..., None]


img = paint_layer(img, for_top, forest_col)

# --- sunlit meadow ----------------------------------------------------------------------
mead_top = ridge(2900, 120, b=3)
img = paint_layer(img, mead_top, lambda: cv.colorize(cv.fbm(5, 20), [(0, (0.28, 0.50, 0.12)), (1, (0.55, 0.72, 0.22))]))

# --- the turquoise lake with a mirrored, rippled reflection -------------------------------
lake_y = 2990
lake = (Y >= lake_y + (cv.fbm(3, 4) - 0.5) * 20)
src_y = np.clip(lake_y - 160 - (Y - lake_y) * 2.4 + np.sin(X / 9 + Y / 3) * 4 * (Y - lake_y) / 300, 0, H - 1).astype(np.float32)
src_x = (X + np.sin(Y / 5) * 2).astype(np.float32)
refl = cv2.remap(img.astype(np.float32), src_x, src_y, cv2.INTER_LINEAR)
water = np.array((0.10, 0.55, 0.58), np.float32)
lake_col = refl * 0.6 + water * 0.4
lake_col *= (0.9 + 0.15 * cv.fbm(4, 60))[..., None]
img = np.where(lake[..., None], lake_col, img)
img += (np.exp(-((Y - lake_y) / 4) ** 2))[..., None] * np.array((0.25, 0.25, 0.22))     # shoreline glint

# --- golden-hour atmosphere ----------------------------------------------------------------
img = cv.glow_blob(img, 600, 1900, 900, (0.18, 0.08, 0.02), power=1.4)
img = np.clip(img, 0, 1)

# --- keep the credits column readable -------------------------------------------------------
cx0, cy0, cx1, cy1 = [int(v) for v in cv.credits]
m = np.zeros((H, W), np.float32)
m[max(0, cy0 - 60):cy1 + 60, max(0, cx0 - 60):cx1 + 60] = 1
m = cv2.GaussianBlur(m, (0, 0), 60)
img *= (1 - 0.35 * m)[..., None]
cv.save((img * 255 + 0.5).astype(np.uint8), sys.argv[1] if len(sys.argv) > 1 else "art.png")
