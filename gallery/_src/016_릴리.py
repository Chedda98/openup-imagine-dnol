"""WOW (릴리): "AI로 마케팅 쪽에서 업무 효율을 크게 줄였을 때 느끼는 감정"

Visual: at the bottom, a pile of scattered task cards (briefs, posts, reports)
tumbling in every direction. Hundreds of tangled threads lift out of that pile and,
as they rise, comb themselves into one smooth stream of light; the cards along it
straighten, line up and brighten, sweeping up into a glowing burst at the top —
clutter -> flow -> lift-off.
"""
import os, sys
SKILL = os.environ.get("WOW_SKILL", "")
sys.path.insert(0, os.path.join(SKILL, "scripts"))
from wowlib import Canvas
import numpy as np, cv2

cv = Canvas(scale=0.5, seed=20261121 + 16)
rng = cv.rng
X, Y = cv.grid()
W, H = cv.W, cv.H
cx0, cy0, cx1, cy1 = cv.credits

# --- background: deep plum night ---------------------------------------------------------
hdr = cv.colorize(cv.fbm(4, 2), [(0, (0.012, 0.004, 0.02)), (1, (0.045, 0.012, 0.05))])

# --- the main stream path (cubic bezier) ---------------------------------------------------
P = np.array([[900, 3250], [1500, 2900], [1350, 2100], [1880, 1330]], np.float32)
def bez(P, t):
    t = np.asarray(t, np.float32)[..., None]
    return ((1 - t) ** 3) * P[0] + 3 * ((1 - t) ** 2) * t * P[1] + 3 * (1 - t) * t ** 2 * P[2] + t ** 3 * P[3]
END = P[3]

# --- tangled threads combing into one stream ----------------------------------------------
glow = np.zeros_like(hdr)
tt = np.linspace(0, 1, 600)
base = bez(P, tt)
for k in range(260):
    # start somewhere in the messy pile, wiggle a lot early, converge later
    sx, sy = rng.uniform(450, 2200), rng.uniform(2950, 3450)
    ph = rng.uniform(0, 2 * np.pi, 2); fr = rng.uniform(4, 11, 2)
    amp = (1 - tt) ** 2.2
    off = np.stack([np.sin(tt * fr[0] + ph[0]) * 140, np.cos(tt * fr[1] + ph[1]) * 110], 1) * amp[:, None]
    start_blend = (1 - tt) ** 3
    pts = base * (1 - start_blend[:, None]) + np.array([sx, sy]) * start_blend[:, None] + off
    pts += rng.normal(0, 6, 2) * (tt[:, None] ** 0.5)        # a little width at the end
    col = np.array([(1.0, 0.35, 0.60), (1.0, 0.55, 0.40), (0.75, 0.40, 1.0), (1.0, 0.80, 0.45)][rng.integers(4)])
    cv2.polylines(glow, [pts.astype(np.int32)], False, tuple(map(float, col * 0.11)), 2, cv2.LINE_AA)
hdr += glow + cv2.GaussianBlur(glow, (0, 0), 5) * 1.2 + cv2.GaussianBlur(glow, (0, 0), 25) * 0.8

# --- task cards: messy at the bottom, aligned and bright along the stream ----------------
def card(img, x, y, w, h, ang, fill, edge, lines):
    box = cv2.boxPoints(((float(x), float(y)), (float(w), float(h)), float(ang))).astype(np.int32)
    cv2.fillPoly(img, [box], tuple(map(float, fill)), cv2.LINE_AA)
    cv2.polylines(img, [box], True, tuple(map(float, edge)), 2, cv2.LINE_AA)
    c, s = np.cos(np.radians(ang)), np.sin(np.radians(ang))
    for i in range(lines):                      # little "text" lines inside
        ly = -h * 0.28 + i * h * 0.2
        lw = w * (0.7 if i else 0.45)
        p0 = (x + c * (-w * 0.35) - s * ly, y + s * (-w * 0.35) + c * ly)
        p1 = (p0[0] + c * lw, p0[1] + s * lw)
        cv2.line(img, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), tuple(map(float, edge * 0.8)), 3, cv2.LINE_AA)

items = []
for _ in range(110):                            # the pile
    x, y = rng.uniform(350, 2250), rng.uniform(2850, 3480)
    items.append((0.0, x, y, rng.uniform(-90, 90)))
for i in range(28):                             # cards riding the stream
    t = 0.15 + 0.8 * i / 27
    p = bez(P, t); p2 = bez(P, min(1, t + 0.01))
    tang = np.degrees(np.arctan2(p2[1] - p[1], p2[0] - p[0]))
    jitter = (1 - t) ** 1.5
    x, y = p + rng.normal(0, 90 * jitter + 10, 2)
    ang = tang + 90 + rng.normal(0, 60 * jitter)
    items.append((t, x, y, ang))
for t, x, y, ang in sorted(items, key=lambda a: a[0]):
    if cx0 - 50 < x < cx1 + 50 and cy0 - 50 < y < cy1 + 50:
        continue
    b = 0.25 + 0.9 * t
    pink = np.array((1.0, 0.45, 0.65)) * (1 - t) + np.array((1.0, 0.62, 0.72)) * t
    fill = np.array((0.08, 0.05, 0.10)) * (1 - t) + pink * 0.28 * t + 0.02
    w, h = (110, 80) if t == 0 else (90 + 30 * t, 66 + 20 * t)
    card(hdr, x, y, w, h, ang, fill * b, pink * b * (0.5 + 0.7 * t), 3)

# --- lift-off burst at the top of the stream -----------------------------------------------
r, th = cv.polar(*END)
hdr += np.exp(-(r / 60) ** 2)[..., None] * np.array((2.5, 2.1, 1.7))
hdr = cv.glow_blob(hdr, END[0], END[1], 380, (0.30, 0.12, 0.22), power=1.6)
rays = (0.5 + 0.5 * np.cos(th * 16 + cv.fbm(2, 3) * 3)) ** 10 * np.exp(-r / 420) * (r > 50)
hdr += rays[..., None] * np.array((1.0, 0.6, 0.7)) * 0.9
hdr = cv.stars(hdr, n=900, color=(1.0, 0.85, 0.9), max_bright=1.0,
               where=np.exp(-(r / 600) ** 2) + 0.01)

# --- tone map ----------------------------------------------------------------------------
hdr = hdr + 0.25 * cv2.GaussianBlur(hdr, (0, 0), 20)
img = 1 - np.exp(-hdr * 1.7)
m = np.zeros((H, W), np.float32)
m[max(0, int(cy0) - 60):int(cy1) + 60, max(0, int(cx0) - 60):int(cx1) + 60] = 1
img *= (1 - 0.4 * cv2.GaussianBlur(m, (0, 0), 70))[..., None]
cv.save((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8), sys.argv[1] if len(sys.argv) > 1 else "art.png")
