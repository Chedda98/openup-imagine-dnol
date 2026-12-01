"""WOW (hea97): "미국에 처음 갔을 때 — 공항에 내린 순간의 낯설고 설레는 기분."

Visual: twilight landing. A sky melting from deep indigo through magenta and coral
into a gold glow on the horizon; a runway of amber edge lights and white centre
lights rushing toward a vanishing point where an unfamiliar city glows; blue
taxiway lights at the sides; a plane with bright landing lights coming down,
trailing a soft streak. Strong perspective = arriving somewhere new.
"""
import os, sys
SKILL = os.environ.get("WOW_SKILL", "")
sys.path.insert(0, os.path.join(SKILL, "scripts"))
from wowlib import Canvas
import numpy as np, cv2

cv = Canvas(scale=0.5, seed=20261121 + 6)
rng = cv.rng
X, Y = cv.grid()
W, H = cv.W, cv.H
hz = 2060                                         # horizon
vx, vy = 1520, hz                                 # vanishing point

# --- twilight sky ---------------------------------------------------------------------
sky_t = np.clip((hz - Y) / 1900, 0, 1)
hdr = cv.colorize(sky_t, [(0.00, (0.80, 0.42, 0.14)), (0.08, (0.62, 0.20, 0.18)),
                          (0.25, (0.28, 0.07, 0.22)), (0.50, (0.07, 0.025, 0.14)),
                          (1.00, (0.005, 0.004, 0.025))])
hdr *= (0.85 + 0.3 * cv.fbm(3, 2))[..., None]
hdr = cv.glow_blob(hdr, vx, hz, 520, (0.55, 0.25, 0.07), power=1.6)          # sun just gone
hdr = cv.stars(hdr, n=900, color=(1.0, 0.95, 0.9), max_bright=0.9,
               where=np.clip((hz - 700 - Y) / 900, 0, 1) ** 2 + 1e-6)

# thin clouds catching the last light
clouds = np.clip(cv.fbm(5, 3) * 1.8 - 0.95, 0, 1) * np.exp(-((Y - (hz - 420)) / 260) ** 2)
hdr += clouds[..., None] * np.array((0.9, 0.45, 0.35), np.float32)

# --- ground ---------------------------------------------------------------------------
ground = Y >= hz
depth = np.clip((Y - hz) / (H - hz), 0, 1)
g_col = cv.colorize(depth, [(0, (0.05, 0.025, 0.035)), (0.15, (0.012, 0.008, 0.016)), (1, (0.002, 0.002, 0.004))])
hdr = np.where(ground[..., None], g_col, hdr)

# far city on the horizon: a band of tiny warm and cool lights
city = np.zeros((H, W), np.float32)
for _ in range(1600):
    x = rng.normal(vx, 520)
    y = hz - abs(rng.normal(0, 8)) + rng.normal(0, 3)
    if 0 <= x < W:
        cv2.circle(city, (int(x), int(y)), 1, float(rng.uniform(0.4, 1.4)), -1, cv2.LINE_AA)
city = city + cv2.GaussianBlur(city, (0, 0), 4) * 1.5
hdr += city[..., None] * np.array((1.0, 0.75, 0.45), np.float32)

# --- runway in perspective ----------------------------------------------------------------
lights = np.zeros_like(hdr)
def ground_pt(lateral, dist):
    """lateral offset (m) and distance (m) -> canvas px, simple pinhole camera."""
    f, cam_h = 900.0, 40.0
    return vx + f * lateral / dist, hz + f * cam_h / dist

def lamp(img, x, y, size, col):
    if 0 <= x < W and 0 <= y < H:
        cv2.circle(img, (int(x), int(y)), max(1, int(size)), col, -1, cv2.LINE_AA)

for dist in np.geomspace(26, 4000, 150):
    s = 160 / dist + 0.6
    for lat in (-22.5, 22.5):                                   # edge lights: warm white / amber
        x, y = ground_pt(lat, dist); lamp(lights, x, y, s, (2.2, 1.5, 0.6))
    if int(np.log(dist) * 40) % 2 == 0:                         # centre line: crisp white
        x, y = ground_pt(0, dist); lamp(lights, x, y, s * 0.8, (2.0, 2.0, 2.2))
    for lat in (-60, 60):                                       # taxiway: blue
        if rng.random() < 0.5:
            x, y = ground_pt(lat, dist * 1.05); lamp(lights, x, y, s * 0.7, (0.3, 0.6, 2.2))
# approach light bars and the green threshold just in front
for dist in (34, 36):
    for lat in np.linspace(-22.5, 22.5, 15):
        x, y = ground_pt(lat, dist); lamp(lights, x, y, 160 / dist, (0.3, 2.2, 0.8))
# runway surface: faint sheen between the edge lights
xl, _ = ground_pt(-22.5, 1.0); xr, _ = ground_pt(22.5, 1.0)
lat_px = (X - vx) / np.clip(Y - hz, 1, None) * 40.0              # lateral metres under each pixel
on_rw = (np.abs(lat_px) < 22.5) & ground
hdr += (on_rw * (0.4 + 0.6 * np.exp(-depth * 3)))[..., None] * np.array((0.05, 0.03, 0.03), np.float32)
lights = lights + cv2.GaussianBlur(lights, (0, 0), 3) * 0.8 + cv2.GaussianBlur(lights, (0, 0), 14) * 0.4
hdr += lights

# --- the plane coming in ------------------------------------------------------------------
px, py = 1640, 1640
ang = np.deg2rad(8)                                              # gentle descent toward the runway
streak = np.zeros((H, W), np.float32)
for i in range(60):                                              # fading trail of the landing lights
    t = i / 60
    x = px + 900 * t * np.cos(ang); y = py - 900 * t * np.sin(ang) * 1.6
    cv2.circle(streak, (int(x), int(y)), 3, float((1 - t) ** 2), -1, cv2.LINE_AA)
streak = cv2.GaussianBlur(streak, (0, 0), 3)
hdr += streak[..., None] * np.array((1.0, 0.85, 0.7), np.float32) * 0.6
ink = (0.008, 0.006, 0.015)
k = 1.5                                                          # plane scale
def P(pts):                                                      # local (x right=tail, y down) -> canvas, tilted nose-down
    c, sn = np.cos(-ang), np.sin(-ang)
    a = np.array(pts, np.float32) * k
    return np.stack([px + a[:, 0] * c - a[:, 1] * sn, py + a[:, 0] * sn + a[:, 1] * c], 1).astype(np.int32)
fus = [[-110, 0], [-100, -7], [-80, -11], [120, -11], [150, -14], [160, -12], [150, 6], [-80, 9], [-102, 6]]
far_wing = [[-10, -9], [30, -9], [70, -34], [60, -34]]
near_wing = [[-20, 5], [30, 5], [85, 52], [68, 54]]
fin = [[110, -11], [150, -11], [168, -62], [152, -62]]
stab = [[128, -4], [160, -4], [175, 16], [165, 16]]
for poly in (fus, far_wing, near_wing, fin, stab):
    cv2.fillPoly(hdr, [P(poly)], ink, cv2.LINE_AA)
cv2.ellipse(hdr, tuple(P([[25, 16]])[0]), (int(16 * k), int(7 * k)), -np.rad2deg(ang), 0, 360, ink, -1, cv2.LINE_AA)  # engine
lx, ly = P([[-60, 10]])[0]
hdr = cv.glow_blob(hdr, lx, ly, 16, (7.0, 6.5, 5.8), power=2)        # landing light
hdr = cv.glow_blob(hdr, lx, ly, 110, (1.0, 0.85, 0.6), power=1.5)
beam = np.exp(-((Y - ly - (X - lx) * -0.45) / (6 + np.clip(lx - X, 0, None) * 0.2)) ** 2)
beam *= (X < lx) * np.exp(-np.clip(lx - X, 0, None) / 450)
hdr += beam[..., None] * np.array((0.5, 0.45, 0.38), np.float32)
bx, by = P([[165, -62]])[0]
hdr = cv.glow_blob(hdr, bx, by, 7, (3.5, 0.2, 0.2), power=2)           # red beacon

img = cv.finish(hdr, exposure=0.95, bloom=True, calm_credits=0.35).astype(np.float32) / 255
img = (np.clip((img - 0.05) / 0.95, 0, 1) * 255 + 0.5).astype(np.uint8)
cv.save(img, sys.argv[1] if len(sys.argv) > 1 else "art.png")
