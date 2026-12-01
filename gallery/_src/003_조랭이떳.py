"""WOW (조랭이떳): "맛있는 디저트를 먹었을 때!!!" — 특히 화이트 초콜릿, 그리고 치즈.

Visual: a glossy, molten marble swirl seen from above — bands of dark chocolate,
milk chocolate, creamy white chocolate and a ribbon of golden cheese spiralling
into a bright creamy centre, with specular sheen like freshly melted chocolate
and a dusting of golden sugar sparkle.
Technique: domain-warped spiral bands (a height field), shaded with a fake normal
for gloss — a solid fluid surface rather than particle streaks.
"""
import os, sys
SKILL = os.environ.get("WOW_SKILL", "")
sys.path.insert(0, os.path.join(SKILL, "scripts"))
from wowlib import Canvas
import numpy as np, cv2

cv = Canvas(scale=0.5, seed=20261121 + 3)
rng = cv.rng
X, Y = cv.grid()
fx, fy = cv.focus[0] - 20, cv.focus[1] + 80
r, th = cv.polar(fx, fy)

# --- molten spiral bands -----------------------------------------------------------
warp1, warp2 = cv.fbm(3, 2) - 0.5, cv.fbm(3, 2) - 0.5
rr = r + 200 * warp1                                      # wobble the radius
u = rr / 430 + 1.0 * th / np.pi + 0.9 * warp2 + 0.9 * np.exp(-r / 500)   # spiral phase
band = (u % 1.0).astype(np.float32)

DARK = (0.09, 0.030, 0.010)
MILK = (0.42, 0.18, 0.06)
CARA = (0.70, 0.38, 0.12)
WHITE = (0.98, 0.90, 0.74)
CHEESE = (1.00, 0.68, 0.10)
stops = [(0.00, DARK), (0.16, DARK), (0.24, MILK), (0.36, MILK), (0.42, CARA),
         (0.48, WHITE), (0.62, WHITE), (0.68, (1.0, 0.85, 0.45)), (0.72, CHEESE),
         (0.82, CHEESE), (0.88, MILK), (1.00, DARK)]
base = cv.colorize(band, stops)

# height field -> normals -> gloss (light from upper-left)
height = cv2.GaussianBlur(np.sin(2 * np.pi * u).astype(np.float32), (0, 0), 3)
height += (cv.fbm(3, 6) - 0.5) * 0.12
gx = cv2.Sobel(height, cv2.CV_32F, 1, 0, ksize=5) / 24
gy = cv2.Sobel(height, cv2.CV_32F, 0, 1, ksize=5) / 24
k = 9.0
nx, ny, nz = -gx * k, -gy * k, np.ones_like(gx)
nl = np.sqrt(nx * nx + ny * ny + nz * nz); nx, ny, nz = nx / nl, ny / nl, nz / nl
L = np.array([-0.5, -0.6, 0.62]); L /= np.linalg.norm(L)
Hh = L + np.array([0, 0, 1.0]); Hh /= np.linalg.norm(Hh)
diff = np.clip(nx * L[0] + ny * L[1] + nz * L[2], 0, 1)
spec = np.clip(nx * Hh[0] + ny * Hh[1] + nz * Hh[2], 0, 1) ** 70

hdr = base * (0.25 + 0.9 * diff)[..., None] + spec[..., None] * np.array((1.6, 1.45, 1.2), np.float32)

# vignette: the swirl melts into dark chocolate at the edges
fade = np.exp(-(r / 1150) ** 2)
hdr = hdr * (0.05 + 0.95 * fade)[..., None]

# creamy white-chocolate heart
hdr = cv.glow_blob(hdr, fx, fy, 110, (1.2, 1.05, 0.80), power=2.4)
hdr = cv.glow_blob(hdr, fx, fy, 380, (0.25, 0.16, 0.06), power=1.6)

# golden sugar dusting near the swirl
hdr = cv.stars(hdr, n=2200, color=(1.0, 0.85, 0.55), max_bright=1.2,
               where=np.exp(-(r / 1100) ** 2) + 0.02)

img = cv.finish(hdr, exposure=1.25, bloom=True, calm_credits=0.65)
cv.save(img, sys.argv[1] if len(sys.argv) > 1 else "art.png")
