"""WOW (BB): "칠흑같이 까만 밤에 하얀 눈이 가득 쏟아지는 순간.
가까이서 보면 눈의 결정체가 반짝거리면서 빛나는 게 너무 예쁘다."

Visual: near-black night, dense snowfall in depth layers (sharp far flakes, soft
out-of-focus near flakes, faint fall streaks), and a few large hexagonal ice
crystals near the focus with prismatic sparkle glints.
"""
import os, sys
SKILL = os.environ.get("WOW_SKILL", "")
sys.path.insert(0, os.path.join(SKILL, "scripts"))
from wowlib import Canvas
import numpy as np, cv2

cv = Canvas(scale=0.5, seed=20261121 + 2)
rng = cv.rng
X, Y = cv.grid()
fx, fy = cv.focus[0] - 60, cv.focus[1] + 120
r, th = cv.polar(fx, fy)
cx0, cy0, cx1, cy1 = cv.credits

# --- pitch-black night with the faintest cold depth ---------------------------
hdr = cv.blank((0.0, 0.0, 0.0))
hdr += cv.colorize(cv.fbm(4, 2), [(0, (0.0, 0.0, 0.0)), (1, (0.004, 0.008, 0.02))])
hdr = cv.glow_blob(hdr, fx, fy, 1100, (0.003, 0.006, 0.016), power=1.4)

# --- falling snow: faint short streaks (motion) -------------------------------
fall = np.pi / 2 + 0.18 + (cv.fbm(3, 2) - 0.5) * 0.35       # mostly down, a little wind
hdr = cv.flow_particles(hdr, fall, n=5000, steps=22, step=1.6, color=(0.75, 0.85, 1.0),
                        intensity=0.025, seed_where=cv.mask + 0.05)

# --- far flakes: dense, tiny, sharp ------------------------------------------
hdr = cv.stars(hdr, n=12000, color=(0.85, 0.92, 1.0), max_bright=1.4, where=cv.mask + 0.05)

# --- near flakes: soft round bokeh discs -------------------------------------
bokeh = np.zeros_like(hdr)
w = (cv.mask + 0.02).ravel(); w /= w.sum()
for idx in rng.choice(cv.W * cv.H, size=260, p=w):
    y, x = divmod(int(idx), cv.W)
    rad = int(rng.integers(4, 22))
    b = rng.uniform(0.25, 0.9) * (8 / (rad + 6))
    cv2.circle(bokeh, (x, y), rad, (0.8 * b, 0.9 * b, 1.0 * b), -1, cv2.LINE_AA)
hdr += cv2.GaussianBlur(bokeh, (0, 0), 3.0)


# --- snow crystals: six-fold dendrites ----------------------------------------
def crystal(layer, x, y, R, rot, lw, branches=4, plate=False):
    pts = []
    for k in range(6):
        a = rot + k * np.pi / 3
        ex, ey = x + R * np.cos(a), y + R * np.sin(a)
        cv2.line(layer, (int(x), int(y)), (int(ex), int(ey)), (1, 1, 1), lw, cv2.LINE_AA)
        pts.append((ex, ey))
        for b in range(1, branches + 1):
            t = b / (branches + 1)
            bx, by = x + R * t * np.cos(a), y + R * t * np.sin(a)
            L = R * (0.42 - 0.3 * t) * (1.1 if b % 2 else 0.75)
            for s in (-1, 1):
                aa = a + s * np.pi / 3
                tx, ty = bx + L * np.cos(aa), by + L * np.sin(aa)
                cv2.line(layer, (int(bx), int(by)), (int(tx), int(ty)), (1, 1, 1), max(1, lw - 1), cv2.LINE_AA)
                # tiny twig on each branch
                mx, my = bx + 0.55 * L * np.cos(aa), by + 0.55 * L * np.sin(aa)
                ta = aa + s * np.pi / 3
                cv2.line(layer, (int(mx), int(my)),
                         (int(mx + 0.35 * L * np.cos(ta)), int(my + 0.35 * L * np.sin(ta))),
                         (1, 1, 1), 1, cv2.LINE_AA)
        # arm tip: small plate
        tri = np.array([[ex + R * 0.08 * np.cos(a + j * np.pi / 3), ey + R * 0.08 * np.sin(a + j * np.pi / 3)]
                        for j in range(6)], np.int32)
        cv2.polylines(layer, [tri], True, (1, 1, 1), 1, cv2.LINE_AA)
    # centre hexagon
    hexa = np.array([[x + R * 0.16 * np.cos(rot + j * np.pi / 3 + np.pi / 6),
                      y + R * 0.16 * np.sin(rot + j * np.pi / 3 + np.pi / 6)] for j in range(6)], np.int32)
    if plate:
        cv2.fillPoly(layer, [hexa], (0.5, 0.5, 0.5), cv2.LINE_AA)
    cv2.polylines(layer, [hexa], True, (1, 1, 1), lw, cv2.LINE_AA)


def glint(hdr, x, y, size, col, strength=1.0):
    """4-point + diagonal sparkle."""
    g = np.zeros((cv.H, cv.W), np.float32)
    for a, s in ((0, 1.0), (np.pi / 2, 1.0), (np.pi / 4, 0.45), (3 * np.pi / 4, 0.45)):
        dx, dy = np.cos(a) * size * s, np.sin(a) * size * s
        cv2.line(g, (int(x - dx), int(y - dy)), (int(x + dx), int(y + dy)), 1.0, 2, cv2.LINE_AA)
    g = cv2.GaussianBlur(g, (0, 0), 1.5) * 1.5 + cv2.GaussianBlur(g, (0, 0), 6)
    hdr += g[..., None] * np.array(col, np.float32) * strength
    return cv.glow_blob(hdr, x, y, size * 0.08, tuple(c * 3 * strength for c in col))


# (dx, dy, R, rotation) relative to the focus — the hero crystals
heroes = [(-30, -40, 300, 0.12, 4, 6), (330, 520, 150, 0.4, 3, 4),
          (-380, 430, 120, -0.2, 3, 3), (260, -420, 95, 0.3, 3, 3),
          (-160, 900, 80, 0.5, 2, 3)]
ice = [(0.75, 0.90, 1.0), (0.85, 0.80, 1.0), (0.70, 1.0, 0.95)]
for i, (dx, dy, R, rot, br, lw) in enumerate(heroes):
    x, y = fx + dx, fy + dy
    if cx0 - R - 40 < x < cx1 + R + 40 and cy0 - R < y < cy1 + R:
        x -= (x - (cx0 - R - 60))                       # nudge left of the credits column
    lay = np.zeros((cv.H, cv.W), np.float32)
    crystal(lay, x, y, R, rot, lw, branches=br, plate=(i == 0))
    sharp = lay + cv2.GaussianBlur(lay, (0, 0), 2) * 0.8
    halo = cv2.GaussianBlur(lay, (0, 0), R * 0.12) * 1.6
    # prismatic tint: cool centre, faint lilac/mint toward the tips
    rr = np.sqrt((X - x) ** 2 + (Y - y) ** 2) / R
    tint = cv.colorize(np.clip(rr, 0, 1), [(0, (0.95, 0.98, 1.0)), (0.6, ice[i % 3]), (1, (0.75, 0.70, 1.0))])
    hdr += (sharp * 1.4)[..., None] * tint + halo[..., None] * np.array((0.35, 0.55, 1.0), np.float32)
    # sparkles on arm tips + centre
    for k in rng.choice(6, size=2 if i == 0 else 1, replace=False):
        a = rot + k * np.pi / 3
        hdr = glint(hdr, x + R * np.cos(a), y + R * np.sin(a), R * 0.35, (0.9, 0.95, 1.0), 0.9)
    if i == 0:
        hdr = glint(hdr, x, y, R * 0.55, (1.0, 1.0, 1.0), 1.1)

# scattered glints on random flakes — "반짝반짝"
w2 = (cv.mask * np.exp(-(r / 1300) ** 2) + 1e-6).ravel(); w2 /= w2.sum()
for idx in rng.choice(cv.W * cv.H, size=28, p=w2):
    y, x = divmod(int(idx), cv.W)
    if cx0 - 40 < x < cx1 + 40:
        continue
    hdr = glint(hdr, x, y, rng.uniform(14, 40), (0.85, 0.92, 1.0), rng.uniform(0.4, 0.8))

img = cv.finish(hdr, exposure=1.1, calm_credits=0.3).astype(np.float32) / 255
img = np.clip((img - 0.16) / 0.84, 0, 1) ** 1.08          # crush the sky to pitch black, keep the sparkle
cv.save((img * 255 + 0.5).astype(np.uint8), sys.argv[1] if len(sys.argv) > 1 else "art.png")
