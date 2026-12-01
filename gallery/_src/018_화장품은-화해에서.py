"""WOW (화장품은 화해에서): a design talk on building a hotel on Mars —
the overwhelming colour of the Martian soil, the scale, the mystery.

Visual: a vast rust-and-butterscotch Martian plain at dusk. A colossal layered mesa
towers on the right; carved into its face, a tiny terraced hotel glows with warm
windows, a few domes at its foot — tiny against the cliff, to feel the scale.
The sun sets small and white with Mars' eerie blue halo, Phobos hangs in the sky,
and fine dust hazes everything into distance.
"""
import os, sys
SKILL = os.environ.get("WOW_SKILL", "")
sys.path.insert(0, os.path.join(SKILL, "scripts"))
from wowlib import Canvas
import numpy as np, cv2

cv = Canvas(scale=0.5, seed=20261121 + 18)
rng = cv.rng
X, Y = cv.grid()
W, H = cv.W, cv.H
cx0, cy0, cx1, cy1 = cv.credits
HZ = 2380.0                                  # horizon
sx, sy = 1560.0, 2120.0                      # setting sun

def noise1d(n, octaves, base, seed):
    r = np.random.default_rng(seed); out = np.zeros(n, np.float32); amp = 1.0; f = base
    for _ in range(octaves):
        k = np.linspace(0, f, n); ctrl = r.uniform(-1, 1, int(f) + 2)
        out += amp * np.interp(k, np.arange(len(ctrl)), ctrl); amp *= 0.5; f *= 2
    return out
xs = np.arange(W, dtype=np.float32)

# --- sky: dusky top, butterscotch middle, pale dust at the horizon ----------------------
v = np.clip(Y / HZ, 0, 1)[..., None]
sky = (np.array((0.10, 0.05, 0.05)) * (1 - v) ** 2 + np.array((0.62, 0.36, 0.22)) * 2 * v * (1 - v)
       + np.array((0.92, 0.70, 0.52)) * v ** 2)
r, th = cv.polar(sx, sy)
blue = np.exp(-(r / 330) ** 1.2)[..., None]
sky = sky * (1 - 0.8 * blue) + np.array((0.55, 0.72, 0.95)) * 0.8 * blue      # Mars' blue sunset
sky += np.exp(-(r / 26) ** 2)[..., None] * 1.5
sky += cv.fbm(5, 3)[..., None] * 0.05 * np.array((1.0, 0.7, 0.5))            # dust texture
img = sky.copy()

# Phobos & Deimos
for (mx, my, mr) in [(1880, 1080, 34), (1660, 1560, 9)]:
    mm = np.exp(-np.maximum(np.hypot(X - mx, (Y - my) * 1.15) - mr, 0) / 1.5)[..., None]
    lit = np.clip(((X - mx) * -0.7 + (Y - my) * 0.3) / mr * 0.5 + 0.6, 0.1, 1)[..., None]
    img = img * (1 - mm) + np.array((0.70, 0.60, 0.52)) * lit * mm

# --- distant mountains, hazed ----------------------------------------------------------
far = HZ - 90 - 110 * noise1d(W, 6, 5, 1) - 40
fm = np.clip((Y - far[None, :]) / 2, 0, 1)[..., None]
img = img * (1 - fm) + np.array((0.72, 0.48, 0.36)) * fm

# --- plain & dunes -----------------------------------------------------------------------
gm = np.clip((Y - HZ) / 2, 0, 1)[..., None]
depth = np.clip((Y - HZ) / (H - HZ), 0, 1)
du = cv.fbm(5, 4)
ridge = 1 - np.abs(np.sin(np.clip(Y - HZ, 0, None) ** 0.75 * 0.35 + du * 9 + X * 0.003))
hs = np.clip(0.5 + 2.2 * cv2.Sobel(ridge.astype(np.float32), cv2.CV_32F, 1, 0, ksize=5) * 0.02, 0, 1)
soil = np.array((0.55, 0.22, 0.10)) * (0.55 + 0.45 * hs[..., None]) * (0.7 + 0.5 * depth[..., None])
soil += du[..., None] * np.array((0.10, 0.04, 0.0))
haze = np.exp(-depth * 5)[..., None]
soil = soil * (1 - haze) + np.array((0.82, 0.58, 0.44)) * haze
img = img * (1 - gm) + soil * gm
# scattered rocks with long shadows
for _ in range(220):
    d = rng.random() ** 2
    y = HZ + 10 + d * (H - HZ); x = rng.uniform(300, W)
    s = 2 + d * 26
    cv2.ellipse(img, (int(x + s * 2), int(y + s * 0.25)), (int(s * 1.6), max(1, int(s * 0.22))), 0, 0, 360, (0.26, 0.10, 0.05), -1, cv2.LINE_AA)
    cv2.ellipse(img, (int(x), int(y)), (int(s), max(1, int(s * 0.6))), 0, 180, 360, (0.62, 0.30, 0.16), -1, cv2.LINE_AA)

# --- the colossal mesa -------------------------------------------------------------------
edge = 1760 + 60 * noise1d(H, 6, 6, 2)                     # left face (x as function of y)
top = 1060 + 50 * noise1d(W, 5, 4, 3)
mesa = (X > edge[:, None]) & (Y > top[None, :]) & (Y < HZ + 40)
mm = cv2.GaussianBlur(mesa.astype(np.float32), (0, 0), 1.2)[..., None]
strata = 0.5 + 0.5 * np.sin(Y * 0.045 + cv.fbm(3, 6) * 3) * np.sin(Y * 0.011)
streak = cv.fbm(4, 8)
face = np.array((0.50, 0.22, 0.12)) * (0.55 + 0.35 * strata[..., None] + 0.25 * streak[..., None])
face *= (0.65 + 0.35 * np.clip((Y - top[None, :]) / 1200, 0, 1))[..., None]
rim = np.exp(-np.maximum(X - edge[:, None], 0) / 25)[..., None] * np.array((0.35, 0.20, 0.12))  # sunlit edge
face += rim
face = face * 0.85 + np.array((0.80, 0.55, 0.42)) * 0.15                                     # dust haze
img = img * (1 - mm) + face * mm

# --- the hotel: terraces of warm light carved into the cliff, domes at the foot ---------
lights = np.zeros_like(img)
for row in range(9):
    yrow = 1640 + row * 72
    x0 = np.interp(yrow, np.arange(H), edge) + 25 + row * 6
    span = 140 + row * 18
    cv2.line(img, (int(x0), int(yrow + 14)), (int(x0 + span), int(yrow + 14)), (0.30, 0.14, 0.08), 3, cv2.LINE_AA)  # balcony
    for k in range(int(span / 16)):
        if rng.random() < 0.82:
            wx = x0 + 6 + k * 16
            c = (1.6, 1.05, 0.55) if rng.random() < 0.85 else (0.7, 1.0, 1.3)
            cv2.rectangle(lights, (int(wx), int(yrow)), (int(wx + 8), int(yrow + 10)), c, -1)
# a vertical glowing elevator shaft
ex = int(np.interp(1600, np.arange(H), edge) + 200)
pass
# domes at the cliff foot
for (dx, rr) in [(1600, 70), (1700, 46), (1520, 36), (1780, 30)]:
    dy = HZ + 30
    dm = np.zeros((H, W), np.float32)
    cv2.ellipse(dm, (dx, int(dy)), (rr, int(rr * 0.85)), 0, 180, 360, 1.0, -1, cv2.LINE_AA)
    img = img * (1 - dm[..., None]) + np.array((0.95, 0.75, 0.55)) * dm[..., None] * 0.6
    cv2.ellipse(lights, (dx, int(dy)), (rr, int(rr * 0.85)), 0, 180, 360, (1.2, 0.85, 0.5), 2, cv2.LINE_AA)
    cv2.ellipse(lights, (dx, int(dy - rr * 0.25)), (int(rr * 0.5), int(rr * 0.3)), 0, 0, 360, (0.7, 0.45, 0.25), -1, cv2.LINE_AA)
# path lights across the plain
for i in range(26):
    t = i / 25
    px = 1560 - t * 900 + 40 * np.sin(t * 6); py = HZ + 40 + t ** 1.6 * 900
    cv2.circle(lights, (int(px), int(py)), int(2 + 4 * t), (1.3, 0.9, 0.5), -1, cv2.LINE_AA)
img += lights + cv2.GaussianBlur(lights, (0, 0), 6) * 0.9 + cv2.GaussianBlur(lights, (0, 0), 30) * 0.4

# --- fine drifting dust + grain ------------------------------------------------------------
dust = cv.fbm(4, 2) * np.exp(-np.abs(Y - HZ) / 500)
img = img * (1 - 0.18 * dust[..., None]) + np.array((0.85, 0.60, 0.45)) * 0.18 * dust[..., None]
img += rng.normal(0, 0.012, img.shape).astype(np.float32)

img = np.clip(img, 0, 1)
m = np.zeros((H, W), np.float32)
m[max(0, int(cy0) - 60):int(cy1) + 60, max(0, int(cx0) - 60):int(cx1) + 60] = 1
img *= (1 - 0.35 * cv2.GaussianBlur(m, (0, 0), 70))[..., None]
cv.save((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8), sys.argv[1] if len(sys.argv) > 1 else "art.png")
