"""WOW (빙수박): "아주 맛있는 음식을 먹고 내가 잘 살고 있구나 하는 생각"

Visual: a warm, dim dinner table; a steaming bowl glows in a pool of golden light,
its steam rising in soft curling ribbons that open into a warm halo with tiny
sparkles — the quiet, full-hearted "I'm doing okay" after a really good meal.
"""
import os, sys
SKILL = os.environ.get("WOW_SKILL", "")
sys.path.insert(0, os.path.join(SKILL, "scripts"))
from wowlib import Canvas
import numpy as np, cv2

cv = Canvas(scale=0.5, seed=20261121 + 14)
rng = cv.rng
X, Y = cv.grid()
W, H = cv.W, cv.H
cx0, cy0, cx1, cy1 = cv.credits
bx, by = 1600.0, 2720.0                    # bowl centre (rim ellipse)
RX, RY = 420.0, 125.0
r, th = cv.polar(bx, by - 500)

# --- background: warm dark room, amber light from above ------------------------------
hdr = cv.colorize(cv.fbm(4, 2), [(0, (0.015, 0.008, 0.004)), (1, (0.05, 0.025, 0.012))])
hdr = cv.glow_blob(hdr, bx, by - 600, 900, (0.05, 0.022, 0.008), power=1.6)

# --- wooden table in perspective ------------------------------------------------------
TY = 2380
tm = np.clip((Y - TY) / 30, 0, 1)
depth = np.clip((Y - TY) / (H - TY), 0, 1)
grain = 0.5 + 0.5 * np.sin(np.clip(Y - TY, 0, None) ** 0.8 * 0.9 + cv.fbm(4, 3) * 14 + X * 0.002)
wood = np.array((0.07, 0.032, 0.013)) * (0.55 + 0.45 * grain[..., None]) * (0.6 + 0.6 * depth[..., None])
pool = np.exp(-(((X - bx) / 900) ** 2 + ((Y - by - 60) / 380) ** 2))[..., None]
wood = wood + pool * np.array((0.10, 0.045, 0.015))
hdr = hdr * (1 - tm[..., None]) + wood * tm[..., None]
# soft shadow of the bowl
sh = np.exp(-(((X - bx - 40) / (RX * 1.05)) ** 2 + ((Y - by - 230) / 70) ** 2))[..., None]
hdr *= (1 - 0.7 * sh)

# --- the bowl --------------------------------------------------------------------------
yy, xx = Y - by, X - bx
# body: lower half-ellipse from rim down to foot
body = ((xx / RX) ** 2 + (np.clip(yy, 0, None) / 250.0) ** 2 < 1) & (yy > 0)
body |= ((xx / RX) ** 2 + (yy / RY) ** 2 < 1)
bm = cv2.GaussianBlur(body.astype(np.float32), (0, 0), 1.5)[..., None]
u = np.clip(xx / RX, -1, 1)
shade = 0.35 + 0.65 * np.clip(0.6 - 0.8 * u, 0, 1) ** 0.8
bowl = np.array((0.92, 0.86, 0.78)) * shade[..., None] * 0.45
spec = np.exp(-(((xx + RX * 0.55) / 30) ** 2 + ((yy - 110) / 80) ** 2))[..., None] * 0.9
hdr = hdr * (1 - bm) + (bowl + spec) * bm
# rim and the food surface (warm broth with garnish)
rim = ((xx / RX) ** 2 + (yy / RY) ** 2 < 1).astype(np.float32)
inner = ((xx / (RX - 22)) ** 2 + ((yy + 4) / (RY - 12)) ** 2 < 1).astype(np.float32)
inner = cv2.GaussianBlur(inner, (0, 0), 1.5)[..., None]
broth = cv.colorize(cv.fbm(5, 6), [(0, (0.30, 0.10, 0.02)), (0.6, (0.55, 0.24, 0.05)), (1, (0.85, 0.50, 0.18))])
hdr = hdr * (1 - inner) + broth * inner
for _ in range(60):
    a = rng.uniform(0, 2 * np.pi); d = np.sqrt(rng.random()) * 0.8
    gx, gy = bx + np.cos(a) * d * (RX - 40), by + np.sin(a) * d * (RY - 25)
    col = [(0.15, 0.55, 0.12), (0.95, 0.20, 0.08), (1.0, 0.92, 0.6)][rng.integers(3)]
    cv2.ellipse(hdr, (int(gx), int(gy)), (int(rng.uniform(5, 13)), int(rng.uniform(3, 6))),
                rng.uniform(0, 180), 0, 360, col, -1, cv2.LINE_AA)
cv2.ellipse(hdr, (int(bx), int(by)), (int(RX), int(RY)), 0, 0, 360, (0.9, 0.82, 0.70), 5, cv2.LINE_AA)

# --- steam: curling ribbons rising up and leaning right into the open wedge -----------
lift = np.clip((by - Y) / 1600, 0, 1)
field = -np.pi / 2 + 0.25 * lift + (cv.fbm(3, 3) - 0.5) * (1.2 + 2.0 * lift)
seeds = np.exp(-(((X - bx) / (RX * 0.8)) ** 2 + ((Y - by + 30) / 60) ** 2)) + 1e-6
steam_col = cv.colorize(cv.fbm(2, 2), [(0, (1.0, 0.85, 0.65)), (1, (1.0, 0.95, 0.88))])
hdr = cv.flow_particles(hdr, field, n=7000, steps=700, step=2.2, color_field=steam_col,
                        intensity=0.011, seed_where=seeds)

# --- warm halo opening above the bowl + floating sparkles -----------------------------
hdr = cv.glow_blob(hdr, bx + 120, by - 900, 520, (0.10, 0.055, 0.02), power=1.8)
hdr = cv.glow_blob(hdr, bx, by - 40, 380, (0.08, 0.04, 0.01), power=2.0)
hdr = cv.stars(hdr, n=900, color=(1.0, 0.85, 0.55), max_bright=1.0,
               where=np.exp(-(r / 650) ** 2) * (Y < by - 120) + 0.005)

hdr = hdr + cv.bloom(hdr, radii=(6, 24, 70), strength=0.25) if False else hdr
blur = cv2.GaussianBlur(hdr, (0, 0), 30)
hdr = hdr + 0.35 * blur
img = 1 - np.exp(-hdr * 2.2)
m = np.zeros((H, W), np.float32)
m[max(0, int(cy0) - 60):int(cy1) + 60, max(0, int(cx0) - 60):int(cx1) + 60] = 1
img *= (1 - 0.45 * cv2.GaussianBlur(m, (0, 0), 70))[..., None]
cv.save((img * 255 + 0.5).astype(np.uint8), sys.argv[1] if len(sys.argv) > 1 else "art.png")
