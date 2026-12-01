"""WOW: "무료 아이콘은 단조롭고, 유료는 디테일을 못 만졌는데 —
AI가 내가 원하는 이모지와 3D 일러스트를 만들어주니 소스 찾는 시간이 사라졌다."

Visual: a flat, grey grid of identical outline icons (the old open-source sameness)
inflates toward the focal point into glossy, colourful 3D spheres & emoji faces,
with a soft radial burst of light behind — flat -> dimensional, searched -> made.
"""
import os, sys
SKILL = os.environ.get("WOW_SKILL", "")
sys.path.insert(0, os.path.join(SKILL, "scripts"))
from wowlib import Canvas
import numpy as np, cv2

cv = Canvas(scale=0.5, seed=1121_7)
rng = cv.rng
fx, fy = cv.focus[0] + 40, cv.focus[1] + 180
r, th = cv.polar(fx, fy)
cx0, cy0, cx1, cy1 = cv.credits

# --- background: deep ink navy with a faint warm bloom at the focus ---------------
hdr = cv.blank((0.0, 0.0, 0.012))
hdr += cv.colorize(cv.fbm(4, 3), [(0, (0.0, 0.0, 0.01)), (1, (0.02, 0.01, 0.05))])
hdr = cv.glow_blob(hdr, fx, fy, 700, (0.10, 0.03, 0.14), power=1.5)

# --- radial burst of light: the "WOW" moment, pastel streaks -----------------------
field = th + (cv.fbm(3, 3) - 0.5) * 0.5
streak_col = cv.colorize(cv.fbm(3, 2), [(0.0, (0.55, 0.45, 1.0)), (0.35, (1.0, 0.55, 0.65)),
                                        (0.7, (1.0, 0.80, 0.45)), (1.0, (0.45, 0.95, 0.85))])
seeds = np.exp(-(r / 260) ** 2) * (cv.fbm(4, 4) ** 3) + 1e-6
hdr = cv.flow_particles(hdr, field, n=9000, steps=520, step=2.0, color_field=streak_col,
                        intensity=0.010, seed_where=seeds,
                        speed_field=0.6 + np.clip(r / 1400, 0, 1.4))

# --- icon grid: flat & grey far away, 3D & colourful near the focus ----------------
PALETTE = [(1.00, 0.35, 0.25), (0.15, 0.85, 0.65), (0.50, 0.30, 1.00), (0.15, 0.55, 1.00),
           (1.00, 0.75, 0.10), (1.00, 0.25, 0.60), (0.40, 0.95, 0.25)]
L = np.array([-0.45, -0.6, 0.66]); L /= np.linalg.norm(L)
H_ = (L + np.array([0, 0, 1.0])); H_ /= np.linalg.norm(H_)


def sphere(img, x, y, rad, col, face=False):
    x0, x1 = int(max(0, x - rad - 2)), int(min(cv.W, x + rad + 3))
    y0, y1 = int(max(0, y - rad - 2)), int(min(cv.H, y + rad + 3))
    if x1 <= x0 or y1 <= y0:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    nx, ny = (xx - x) / rad, (yy - y) / rad
    d2 = nx * nx + ny * ny
    inside = d2 < 1.0
    nz = np.sqrt(np.clip(1 - d2, 0, 1))
    diff = np.clip(nx * L[0] + ny * L[1] + nz * L[2], 0, 1)
    spec = np.clip(nx * H_[0] + ny * H_[1] + nz * H_[2], 0, 1) ** 60
    rim = (1 - nz) ** 3                          # soft rim light from the burst behind
    c = np.array(col, np.float32)
    shade = (0.06 + 0.85 * diff)[..., None] * c + spec[..., None] * 2.2 + rim[..., None] * c * 0.6
    edge = np.clip((1 - np.sqrt(d2)) * rad, 0, 1)[..., None]   # anti-aliased edge
    patch = img[y0:y1, x0:x1]
    patch[:] = patch * (1 - edge) + shade * 0.9 * edge
    # contact shadow-ish darkening below-right
    if face:
        ink = (0.04, 0.03, 0.06)
        ex = rad * 0.30; ey = rad * 0.18; er = max(1, int(rad * 0.11))
        for sx in (-1, 1):
            cv2.ellipse(img, (int(x + sx * ex), int(y - ey)), (er, int(er * 1.5)), 0, 0, 360, ink, -1, cv2.LINE_AA)
        cv2.ellipse(img, (int(x), int(y + rad * 0.12)), (int(rad * 0.38), int(rad * 0.30)),
                    0, 15, 165, ink, max(2, int(rad * 0.07)), cv2.LINE_AA)
        for sx in (-1, 1):  # cheeks
            cv.glow_blob(img, x + sx * rad * 0.52, y + rad * 0.15, rad * 0.14, (0.5, 0.12, 0.15))


spacing = 104
items = []
for gy in np.arange(spacing / 2, cv.H, spacing):
    for gx in np.arange(spacing / 2, cv.W, spacing):
        jx, jy = gx + rng.normal(0, 3), gy + rng.normal(0, 3)
        ix, iy = int(min(cv.W - 1, jx)), int(min(cv.H - 1, jy))
        if cv.mask[iy, ix] < 0.2:
            continue
        if cx0 - 60 < jx < cx1 + 60 and cy0 - 60 < jy < cy1 + 60:
            continue                                     # keep the credits column calm
        d = np.hypot(jx - fx, jy - fy)
        items.append((d, jx, jy))

R = 1250.0
# draw far -> near so the big 3D pieces sit on top
for d, x, y in sorted(items, key=lambda t: -t[0]):
    t = float(np.clip(1 - d / R, 0, 1))
    t = t ** 1.4 + rng.normal(0, 0.03)
    if t < 0.12:
        # flat, grey, identical outline icon — the old "free icon" sameness
        g = (0.16, 0.16, 0.19)
        s = 16
        cv2.rectangle(hdr, (int(x - s), int(y - s)), (int(x + s), int(y + s)), g, 3, cv2.LINE_AA)
        cv2.circle(hdr, (int(x), int(y)), 6, g, 3, cv2.LINE_AA)
    elif t < 0.3:
        # waking up: flat coloured discs, no depth yet
        col = np.array(PALETTE[rng.integers(len(PALETTE))]) * (0.25 + 1.5 * t)
        cv2.circle(hdr, (int(x), int(y)), int(12 + 22 * t), tuple(map(float, col * 0.6)), -1, cv2.LINE_AA)
    else:
        rad = 16 + 46 * t + rng.normal(0, 3)
        ox, oy = rng.normal(0, 10 * t, 2)
        sphere(hdr, x + ox, y + oy, rad, PALETTE[rng.integers(len(PALETTE))],
               face=(t > 0.55 and rng.random() < 0.18))

# --- a few hero pieces near the focus: big glossy emoji orbs -----------------------
for (dx, dy, rad, ci, face) in [(-40, -30, 150, 4, True), (230, 210, 95, 1, False),
                                (-260, 240, 110, 2, True), (120, -300, 70, 5, False),
                                (-120, 470, 80, 3, False), (320, -40, 60, 0, True)]:
    sphere(hdr, fx + dx, fy + dy, rad, PALETTE[ci], face=face)

# sparkles around the hero cluster
hdr = cv.stars(hdr, n=1500, color=(1.0, 0.92, 0.85), where=np.exp(-(r / 700) ** 2) + 0.02)

cv.save(cv.finish(hdr, exposure=1.0, calm_credits=0.35), sys.argv[1] if len(sys.argv) > 1 else "art.png")
