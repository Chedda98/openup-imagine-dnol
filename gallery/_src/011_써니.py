"""WOW (써니): "첫 조카가 어린이집에 등원하고, 올해 첫 크리스마스를 맞이했어."

Visual (no person depicted): a deep navy snowy night; a Christmas tree made of light —
three strands of warm bulbs spiralling down a cone, front bulbs bright, back bulbs
dim — with a glowing gold star on top; under it, wrapped presents and a small
yellow daycare backpack waiting for the first Christmas morning; soft snow and
bokeh lights all around.
"""
import os, sys
SKILL = os.environ.get("WOW_SKILL", "")
sys.path.insert(0, os.path.join(SKILL, "scripts"))
from wowlib import Canvas
import numpy as np, cv2

cv = Canvas(scale=0.5, seed=20261121 + 11)
rng = cv.rng
X, Y = cv.grid()
W, H = cv.W, cv.H
cx0, cy0, cx1, cy1 = cv.credits
tx, apex, base = 1600, 1760, 3020                 # tree centre x, top y, bottom y
halfw = 470

# --- night backdrop ------------------------------------------------------------------
hdr = cv.colorize(np.clip((Y - 600) / 2900, 0, 1), [(0, (0.004, 0.008, 0.03)), (1, (0.02, 0.025, 0.07))])
hdr = cv.glow_blob(hdr, tx, base + 80, 600, (0.14, 0.06, 0.02), power=1.7)          # warm glow on the floor
floor = Y > base + 40
hdr = np.where(floor[..., None], hdr * 0.6 + np.array((0.05, 0.03, 0.03), np.float32), hdr)

# background bokeh: out-of-focus lights
bok = np.zeros_like(hdr)
for _ in range(120):
    x, y = rng.uniform(0, W), rng.uniform(800, H)
    if cx0 - 80 < x < cx1 + 80:
        continue
    col = [(1.0, 0.7, 0.3), (1.0, 0.3, 0.25), (0.4, 0.9, 0.5), (0.5, 0.6, 1.0)][rng.integers(4)]
    r = int(rng.integers(10, 34))
    cv2.circle(bok, (int(x), int(y)), r, tuple(c * 0.12 for c in col), -1, cv2.LINE_AA)
hdr += cv2.GaussianBlur(bok, (0, 0), 4)

# --- the tree of light -------------------------------------------------------------------
lights = np.zeros_like(hdr)
# faint green body of the tree so the lights sit on something
body = np.zeros((H, W), np.float32)
cv2.fillPoly(body, [np.array([[tx, apex], [tx - halfw, base], [tx + halfw, base]], np.int32)], 1.0, cv2.LINE_AA)
body = cv2.GaussianBlur(body, (0, 0), 30) * (0.6 + 0.6 * cv.fbm(5, 30))
hdr += body[..., None] * np.array((0.0, 0.07, 0.03), np.float32)

turns = 7.5
for strand, phase in enumerate((0.0, 2.1, 4.2)):
    t = np.linspace(0.02, 1, 520)
    ang = t * turns * 2 * np.pi + phase
    x = tx + t * halfw * np.sin(ang)
    y = apex + t * (base - apex) + np.cos(ang) * t * 40      # slight ellipse for perspective
    z = np.cos(ang)                                           # +1 in front, -1 behind
    # wire
    pts = np.stack([x, y], 1).astype(np.int32)
    for i in range(len(pts) - 1):
        if z[i] > -0.2:
            cv2.line(lights, tuple(map(int, pts[i])), tuple(map(int, pts[i + 1])), (0.12, 0.09, 0.04), 2, cv2.LINE_AA)
    for i in range(0, len(t), 4):
        b = 0.35 + 0.65 * (z[i] + 1) / 2
        r_ = rng.random()
        col = (2.4, 1.6, 0.6) if r_ < 0.6 else (2.4, 0.5, 0.35) if r_ < 0.75 else (0.6, 2.0, 0.8) if r_ < 0.88 else (0.7, 0.9, 2.4)
        cv2.circle(lights, (int(x[i]), int(y[i])), int(3 + 4 * t[i] * b), tuple(c * b for c in col), -1, cv2.LINE_AA)
lights = lights + cv2.GaussianBlur(lights, (0, 0), 4) * 1.0 + cv2.GaussianBlur(lights, (0, 0), 18) * 0.5
hdr += lights

# gold star on top
pts = []
for k in range(10):
    r_ = 62 if k % 2 == 0 else 26
    a = k * np.pi / 5 - np.pi / 2
    pts.append([tx + r_ * np.cos(a), apex - 40 + r_ * np.sin(a)])
st = np.zeros((H, W), np.float32)
cv2.fillPoly(st, [np.array(pts, np.int32)], 1.0, cv2.LINE_AA)
hdr += st[..., None] * np.array((3.0, 2.2, 0.8), np.float32)
hdr = cv.glow_blob(hdr, tx, apex - 40, 160, (0.8, 0.5, 0.15), power=1.4)

# --- presents + the little yellow daycare backpack ---------------------------------------
def box(x, y, w, h, col, rib):
    cv2.rectangle(hdr, (int(x), int(y)), (int(x + w), int(y + h)), col, -1, cv2.LINE_AA)
    cv2.rectangle(hdr, (int(x), int(y)), (int(x + w), int(y + h * 0.18)), tuple(c * 1.15 for c in col), -1, cv2.LINE_AA)  # lid
    cv2.rectangle(hdr, (int(x + w * 0.44), int(y)), (int(x + w * 0.56), int(y + h)), rib, -1, cv2.LINE_AA)
    for sx in (-1, 1):
        cv2.ellipse(hdr, (int(x + w / 2 + sx * w * 0.12), int(y - h * 0.06)), (int(w * 0.13), int(h * 0.09)), 0, 0, 360, rib, max(3, int(w * 0.035)), cv2.LINE_AA)

box(tx - 470, base - 150, 230, 180, (0.55, 0.06, 0.06), (1.0, 0.8, 0.35))
box(tx + 220, base - 120, 200, 150, (0.06, 0.35, 0.18), (1.0, 0.85, 0.85))
box(tx - 260, base - 60, 150, 105, (0.80, 0.78, 0.72), (0.75, 0.10, 0.10))

bx, by = tx + 40, base - 175                                     # little yellow daycare backpack (front view)
Yel, Dk, Pk = (1.0, 0.76, 0.10), (0.55, 0.35, 0.05), (1.0, 0.58, 0.08)
cv2.ellipse(hdr, (int(bx), int(by - 18)), (34, 26), 0, 180, 360, Dk, 9, cv2.LINE_AA)               # top handle
cv2.ellipse(hdr, (int(bx - 92), int(by + 95)), (20, 70), 8, 0, 360, (0.85, 0.60, 0.08), -1, cv2.LINE_AA)  # shoulder straps peeking out
cv2.ellipse(hdr, (int(bx + 92), int(by + 95)), (20, 70), -8, 0, 360, (0.85, 0.60, 0.08), -1, cv2.LINE_AA)
body_pts = cv2.ellipse2Poly((int(bx), int(by + 40)), (95, 70), 0, 180, 360, 5)
body_pts = np.vstack([body_pts, [[bx + 95, by + 200], [bx - 95, by + 200]]]).astype(np.int32)
cv2.fillPoly(hdr, [body_pts], Yel, cv2.LINE_AA)
cv2.ellipse(hdr, (int(bx), int(by + 40)), (82, 58), 0, 190, 350, Dk, 4, cv2.LINE_AA)               # zipper arc
cv2.rectangle(hdr, (int(bx - 62), int(by + 110)), (int(bx + 62), int(by + 188)), Pk, -1, cv2.LINE_AA)  # front pocket
cv2.ellipse(hdr, (int(bx), int(by + 110)), (62, 26), 0, 0, 180, Pk, -1, cv2.LINE_AA)                # pocket flap
cv2.ellipse(hdr, (int(bx), int(by + 110)), (62, 26), 0, 0, 180, Dk, 3, cv2.LINE_AA)
pts = [[bx + (16 if k % 2 == 0 else 7) * np.cos(k * np.pi / 5 - np.pi / 2),
        by + 158 + (16 if k % 2 == 0 else 7) * np.sin(k * np.pi / 5 - np.pi / 2)] for k in range(10)]
cv2.fillPoly(hdr, [np.array(pts, np.int32)], (1.8, 1.8, 1.8), cv2.LINE_AA)                          # star badge
hdr = cv.glow_blob(hdr, bx, by + 120, 160, (0.10, 0.07, 0.01), power=1.6)                           # tree light on it

# --- falling snow -------------------------------------------------------------------------
snow = np.zeros_like(hdr)
for _ in range(900):
    x, y = rng.uniform(0, W), rng.uniform(0, H)
    r = rng.choice([1, 1, 2, 2, 3, 5])
    cv2.circle(snow, (int(x), int(y)), int(r), (0.8, 0.85, 1.0), -1, cv2.LINE_AA)
hdr += cv2.GaussianBlur(snow, (0, 0), 1.2) * 0.9

img = cv.finish(hdr, exposure=1.1, bloom=True, calm_credits=0.4).astype(np.float32) / 255
img = (np.clip((img - 0.06) / 0.94, 0, 1) * 255 + 0.5).astype(np.uint8)
cv.save(img, sys.argv[1] if len(sys.argv) > 1 else "art.png")
