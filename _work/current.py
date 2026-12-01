"""WOW (강서구불주먹): "비 예보 없었는데 비 오니까 갑자기 가방에서 우산 꺼내준 친구"

Visual: a sudden downpour on a blue-grey city evening — streaks of rain, blurred
street lights, a wet pavement mirroring everything. In the middle of it a bright
yellow umbrella has just popped open, glowing warm like a little shelter of light,
two friends side by side beneath it (seen from behind), raindrops bouncing off
the canopy in sparkles.
"""
import os, sys
SKILL = os.environ.get("WOW_SKILL", "")
sys.path.insert(0, os.path.join(SKILL, "scripts"))
from wowlib import Canvas
import numpy as np, cv2

cv = Canvas(scale=0.5, seed=20261121 + 26)
rng = cv.rng
X, Y = cv.grid()
W, H = cv.W, cv.H
cx0, cy0, cx1, cy1 = cv.credits
GY = 2960.0                                     # ground line
ux, uy, UR = 1640.0, 2330.0, 340.0              # umbrella centre (rim), radius

# --- rainy city evening --------------------------------------------------------------------
v = np.clip((Y - 700) / (GY - 700), 0, 1)[..., None]
img = np.array((0.05, 0.07, 0.11)) * (1 - v) + np.array((0.16, 0.19, 0.25)) * v
img += (cv.fbm(4, 2) - 0.5)[..., None] * 0.05
# soft building blocks + blurred lights
bld = np.zeros_like(img)
x = 300
while x < W:
    bw = rng.integers(120, 260); top = rng.integers(1300, 2200)
    cv2.rectangle(bld, (int(x), int(top)), (int(x + bw), int(GY)), (0.07, 0.08, 0.11), -1)
    x += bw + rng.integers(10, 50)
img = np.maximum(img * 0.7, bld) * 0.6 + img * 0.4
lights = np.zeros_like(img)
for _ in range(120):
    x, y = rng.uniform(300, W), rng.uniform(1300, GY - 30)
    col = np.array([(1.0, 0.70, 0.35), (1.0, 0.45, 0.35), (0.45, 0.75, 1.0), (1.0, 0.90, 0.7)][rng.integers(4)])
    cv2.circle(lights, (int(x), int(y)), int(rng.uniform(10, 45)), tuple(map(float, col * rng.uniform(0.15, 0.5))), -1, cv2.LINE_AA)
img += cv2.GaussianBlur(lights, (0, 0), 10)
# a couple of street lamps
for lx in (1050, 2150):
    cv2.line(img, (lx, 1500), (lx, int(GY)), (0.05, 0.05, 0.06), 10, cv2.LINE_AA)
    lamp = np.exp(-(((X - lx) / 140) ** 2 + ((Y - 1500) / 140) ** 2))[..., None]
    img += lamp * np.array((1.0, 0.75, 0.40)) * 0.8
    cone = np.clip(1 - np.abs(X - lx) / (60 + (Y - 1500) * 0.35), 0, 1) * (Y > 1500) * (Y < GY)
    img += (cone * 0.10)[..., None] * np.array((1.0, 0.8, 0.5))

# --- the umbrella + friends (drawn on a separate layer so it can be mirrored) -----------
fg = np.zeros_like(img); fa = np.zeros((H, W), np.float32)
def put(mask, col):
    global fg, fa
    m = mask[..., None]
    fg = fg * (1 - m) + np.array(col) * m if np.ndim(col) == 1 else fg * (1 - m) + col * m
    fa = np.maximum(fa, mask)
# warm glow under the canopy
under = np.exp(-(((X - ux) / 330) ** 2 + ((Y - uy - 220) / 300) ** 2))
# two friends seen from behind, leaning in a little toward each other
def person(px, lean, coat, hair, bag=False):
    m = np.zeros((H, W), np.float32); hm = np.zeros((H, W), np.float32)
    hy = uy + 95                                     # head centre
    cv2.circle(hm, (int(px + lean * 30), int(hy)), 42, 1.0, -1, cv2.LINE_AA)                 # head (hair)
    cv2.rectangle(m, (int(px + lean * 26 - 14), int(hy + 30)), (int(px + lean * 26 + 14), int(hy + 60)), 1.0, -1)   # neck
    sh_y = hy + 70
    cv2.ellipse(m, (int(px + lean * 20), int(sh_y + 25)), (82, 34), lean * 4, 180, 360, 1.0, -1, cv2.LINE_AA)       # shoulders
    torso = np.array([[px + lean * 20 - 82, sh_y + 25], [px + lean * 20 + 82, sh_y + 25],
                      [px + 70, sh_y + 330], [px - 70, sh_y + 330]], np.int32)
    cv2.fillPoly(m, [torso], 1.0, cv2.LINE_AA)                                                        # coat
    for side in (-1, 1):                                                                              # arms
        cv2.line(m, (int(px + lean * 20 + side * 74), int(sh_y + 30)), (int(px + side * 82), int(sh_y + 250)), 1.0, 30, cv2.LINE_AA)
    for side in (-1, 1):                                                                              # legs
        leg = np.array([[px + side * 8, sh_y + 320], [px + side * 58, sh_y + 320],
                        [px + side * 44, GY - 18], [px + side * 14, GY - 18]], np.int32)
        cv2.fillPoly(m, [leg], 1.0, cv2.LINE_AA)
        cv2.ellipse(m, (int(px + side * 30), int(GY - 12)), (24, 11), 0, 0, 360, 1.0, -1, cv2.LINE_AA)  # shoes
    if bag:
        cv2.rectangle(m, (int(px - 120), int(sh_y + 140)), (int(px - 62), int(sh_y + 230)), 1.0, -1)
        cv2.line(m, (int(px - 90), int(sh_y + 140)), (int(px + lean * 20 - 40), int(sh_y + 15)), 1.0, 6, cv2.LINE_AA)
    m = cv2.GaussianBlur(m, (0, 0), 1.0); hm = cv2.GaussianBlur(hm, (0, 0), 1.0)
    lit = (0.65 + 1.0 * under[..., None])
    put(m, np.array(coat)[None, None, :] * lit)
    put(hm, np.array(hair)[None, None, :] * lit)
    full = np.maximum(m, hm)
    rim = np.clip(full - cv2.erode(full, np.ones((5, 5), np.uint8)), 0, 1) * under * 1.3
    global fg
    fg += rim[..., None] * np.array((1.0, 0.8, 0.4))
person(ux - 92, 1, (0.12, 0.16, 0.30), (0.05, 0.04, 0.04), bag=True)
person(ux + 100, -1, (0.34, 0.12, 0.14), (0.10, 0.07, 0.05))
# handle + shaft
cv2.line(fg, (int(ux + 10), int(uy - 10)), (int(ux + 10), int(uy + 260)), (0.15, 0.13, 0.12), 8, cv2.LINE_AA)
cv2.ellipse(fg, (int(ux + 30), int(uy + 260)), (20, 22), 0, 0, 180, (0.35, 0.20, 0.10), 9, cv2.LINE_AA)
cv2.line(fa, (int(ux + 10), int(uy - 10)), (int(ux + 10), int(uy + 260)), 1.0, 8, cv2.LINE_AA)
# canopy: domed, 8 panels with ribs and a scalloped rim
can = np.zeros((H, W), np.float32)
cv2.ellipse(can, (int(ux), int(uy)), (int(UR), int(UR * 0.62)), 0, 180, 360, 1.0, -1, cv2.LINE_AA)
ribs_x = [ux + UR * np.cos(np.pi + k * np.pi / 8) for k in range(9)]
for k in range(8):                                             # scallops between rib tips
    xa, xb = ribs_x[k], ribs_x[k + 1]
    cv2.ellipse(can, (int((xa + xb) / 2), int(uy)), (int(abs(xb - xa) / 2), 26), 0, 0, 180, 1.0, -1, cv2.LINE_AA)
can = cv2.GaussianBlur(can, (0, 0), 1.0)
ang = np.arctan2((Y - uy) / 0.62, X - ux)
panel = (np.floor((ang + np.pi) / (np.pi / 8)) % 2)[..., None]
nx = np.clip((X - ux) / UR, -1, 1)
light = (0.75 + 0.35 * np.clip(-nx * 0.6 + 0.5 - (Y - uy) / UR * 0.3, 0, 1))[..., None]
yel = np.array((1.0, 0.78, 0.12)) * (0.9 + 0.12 * panel) * light
put(can, yel)
for k in range(9):
    cv2.line(fg, (int(ux), int(uy - UR * 0.62)), (int(ribs_x[k]), int(uy + 4)), (0.75, 0.52, 0.06), 3, cv2.LINE_AA)
cv2.line(fg, (int(ux), int(uy - UR * 0.62)), (int(ux), int(uy - UR * 0.62 - 40)), (0.2, 0.2, 0.2), 7, cv2.LINE_AA)
cv2.line(fa, (int(ux), int(uy - UR * 0.62)), (int(ux), int(uy - UR * 0.62 - 40)), 1.0, 7, cv2.LINE_AA)
# wet sheen on the canopy
sheen = np.exp(-(((X - ux + 120) / 110) ** 2 + ((Y - uy + 150) / 50) ** 2)) * can
fg += sheen[..., None] * 0.35
# compose foreground over scene + warm halo
img += under[..., None] * np.array((0.35, 0.24, 0.08)) * (Y < GY)[..., None]
img = img * (1 - fa[..., None]) + fg * fa[..., None] + (fg * (1 - fa[..., None])).clip(0, None)

# --- wet ground: mirrored, rippled reflection --------------------------------------------
yy = np.clip(2 * GY - Y, 0, H - 1).astype(np.float32)
rip = 6 * np.sin(Y * 0.25 + cv.fbm(3, 6) * 12) * np.clip((Y - GY) / 200, 0, 1)
refl = cv2.remap(img, (X + rip).astype(np.float32), yy, cv2.INTER_LINEAR)
refl = cv2.GaussianBlur(refl, (0, 0), 3)
gm = (Y >= GY)[..., None].astype(np.float32)
ground = np.array((0.08, 0.09, 0.11)) + refl * 0.55 * (1 - 0.4 * np.clip((Y - GY) / 500, 0, 1))[..., None]
img = img * (1 - gm) + ground * gm

# --- rain: streaks, splashes, drops bouncing off the umbrella --------------------------
rain = np.zeros((H, W), np.float32)
for _ in range(5000):
    x, y = rng.uniform(0, W + 200), rng.uniform(600, H)
    ln = rng.uniform(25, 70)
    if np.hypot(x - ux, (y - uy) / 0.62) < UR and y > uy - UR * 0.62 and y < GY:     # sheltered
        if y > uy - 20: continue
    cv2.line(rain, (int(x), int(y)), (int(x - ln * 0.18), int(y + ln)), float(rng.uniform(0.15, 0.5)), 1, cv2.LINE_AA)
img += rain[..., None] * np.array((0.75, 0.82, 0.95))
for _ in range(110):                                       # splashes on the ground
    x, y = rng.uniform(300, W), rng.uniform(GY + 10, H)
    s = 0.4 + (y - GY) / (H - GY)
    cv2.ellipse(img, (int(x), int(y)), (int(10 * s), int(3 * s)), 0, 0, 360, (0.40, 0.45, 0.55), 1, cv2.LINE_AA)
for k in range(60):                                        # bouncing sparkles on the canopy
    a = rng.uniform(np.pi * 1.05, np.pi * 1.95)
    px, py = ux + np.cos(a) * UR * rng.uniform(0.5, 1.0), uy + np.sin(a) * UR * 0.62 * rng.uniform(0.6, 1.0)
    for j in range(3):
        b = rng.uniform(-2.6, -0.5)
        cv2.circle(img, (int(px + np.cos(b) * 18 * (j + 1)), int(py + np.sin(b) * 14 * (j + 1))), 2, (1.0, 0.95, 0.75), -1, cv2.LINE_AA)
glow = cv2.GaussianBlur(np.clip(img - 0.7, 0, 1), (0, 0), 14)
img = img + glow * 0.8

img = np.clip(img, 0, 1)
m = np.zeros((H, W), np.float32)
m[max(0, int(cy0) - 60):int(cy1) + 60, max(0, int(cx0) - 60):int(cx1) + 60] = 1
img *= (1 - 0.4 * cv2.GaussianBlur(m, (0, 0), 70))[..., None]
cv.save((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8), sys.argv[1] if len(sys.argv) > 1 else "art.png")
