"""WOW (goodsilver): "오랜만에 간 (나만 좋아하는) 카페에서 내가 저번에 시킨 메뉴를 기억해주심
— 특이한 거였나, 어쩌구저쩌구 프라푸치노.."

Visual: a small, warm hidden café in golden afternoon light — pendant lamps, soft
bokeh, a wooden counter. On it stands *that* drink: a quirky layered frappuccino
(matcha, strawberry swirl, a cloud of cream and a caramel zigzag). Floating above,
a little sepia "memory bubble" holds the very same cup from last time, joined by a
trail of tiny dots and a heart — the barista remembered.
"""
import os, sys
SKILL = os.environ.get("WOW_SKILL", "")
sys.path.insert(0, os.path.join(SKILL, "scripts"))
from wowlib import Canvas
import numpy as np, cv2

cv = Canvas(scale=0.5, seed=20261121 + 22)
rng = cv.rng
X, Y = cv.grid()
W, H = cv.W, cv.H
cx0, cy0, cx1, cy1 = cv.credits
CT = 2930.0                                    # counter top

# --- café interior: warm dusk walls + bokeh ------------------------------------------------
v = np.clip(Y / CT, 0, 1)[..., None]
img = np.array((0.16, 0.09, 0.06)) * (1 - v) + np.array((0.42, 0.26, 0.15)) * v
img += cv.fbm(4, 3)[..., None] * 0.04
# window with afternoon light (left back)
win = ((X > 1250) & (X < 1620) & (Y > 1750) & (Y < 2500)).astype(np.float32)
win = cv2.GaussianBlur(win, (0, 0), 4)[..., None]
img = img * (1 - win) + (np.array((1.0, 0.80, 0.52)) * (0.8 + 0.2 * cv.fbm(3, 4)[..., None])) * win
for xx in (1435,):
    cv2.line(img, (xx, 1750), (xx, 2500), (0.25, 0.15, 0.09), 10)
cv2.line(img, (1250, 2120), (1620, 2120), (0.25, 0.15, 0.09), 10)
cv2.rectangle(img, (1250, 1750), (1620, 2500), (0.22, 0.13, 0.08), 14)
# a shelf with little jars/cups on the right wall
cv2.rectangle(img, (1720, 2180), (2265, 2200), (0.20, 0.12, 0.07), -1)
for k in range(7):
    jx = 1750 + k * 70
    if cx0 - 40 < jx < cx1 + 40: continue
    h = rng.integers(50, 110)
    col = [(0.75, 0.62, 0.45), (0.55, 0.32, 0.22), (0.85, 0.80, 0.70), (0.40, 0.48, 0.35)][rng.integers(4)]
    cv2.rectangle(img, (jx, 2180 - h), (jx + 45, 2180), col, -1, cv2.LINE_AA)
bok = np.zeros_like(img)
for _ in range(90):
    x, y = rng.uniform(300, W), rng.uniform(900, 2800)
    rr = rng.uniform(18, 70)
    col = np.array((1.0, 0.72, 0.38)) * rng.uniform(0.05, 0.16)
    cv2.circle(bok, (int(x), int(y)), int(rr), tuple(map(float, col)), -1, cv2.LINE_AA)
img += cv2.GaussianBlur(bok, (0, 0), 6)
# pendant lamps
glow = np.zeros_like(img)
for (lx, ly) in [(1960, 1300)]:
    cv2.line(img, (lx, 0), (lx, ly - 60), (0.08, 0.05, 0.04), 3, cv2.LINE_AA)
    shade = np.array([[lx - 70, ly], [lx + 70, ly], [lx + 25, ly - 70], [lx - 25, ly - 70]], np.int32)
    cv2.fillPoly(img, [shade], (0.10, 0.07, 0.05), cv2.LINE_AA)
    cv2.ellipse(glow, (lx, ly + 6), (40, 16), 0, 0, 360, (2.0, 1.5, 0.8), -1, cv2.LINE_AA)
    glow += np.exp(-(((X - lx) / 260) ** 2 + ((Y - ly - 120) / 300) ** 2))[..., None] * np.array((0.16, 0.10, 0.04))

# --- wooden counter -------------------------------------------------------------------------
cm = (Y >= CT)[..., None].astype(np.float32)
grain = 0.5 + 0.5 * np.sin(X * 0.02 + cv.fbm(4, 4) * 12 + np.clip(Y - CT, 0, None) * 0.05)
wood = np.array((0.36, 0.20, 0.10)) * (0.7 + 0.35 * grain[..., None]) * (1 - 0.35 * np.clip((Y - CT) / 500, 0, 1)[..., None])
img = img * (1 - cm) + wood * cm
cv2.line(img, (0, int(CT)), (W, int(CT)), (0.65, 0.45, 0.28), 4, cv2.LINE_AA)

# --- the drink -----------------------------------------------------------------------------
def frappe(img, cx, base, hgt, sc, sepia=False):
    tw, bw = 150 * sc, 112 * sc
    top = base - hgt * sc
    def xs_at(y):
        f = (y - top) / (base - top)
        return tw + (bw - tw) * f
    layers = [(0.00, (0.90, 0.88, 0.82)), (0.18, (0.95, 0.55, 0.62)), (0.42, (0.98, 0.80, 0.82)),
              (0.55, (0.55, 0.75, 0.35)), (1.00, None)]
    for i in range(len(layers) - 1):
        f0, col = layers[i]; f1 = layers[i + 1][0]
        y0, y1 = top + f0 * (base - top), top + f1 * (base - top)
        pts = []
        for y in np.linspace(y0, y1, 12):
            pts.append((cx - xs_at(y) + (6 * sc * np.sin(y * 0.06) if i == 1 else 0), y))
        for y in np.linspace(y1, y0, 12):
            pts.append((cx + xs_at(y) + (6 * sc * np.sin(y * 0.06) if i == 1 else 0), y))
        c = np.array(col)
        if sepia: c = np.array((0.85, 0.70, 0.52)) * c.mean() * 1.2
        cv2.fillPoly(img, [np.array(pts, np.int32)], tuple(map(float, c)), cv2.LINE_AA)
    # cup outline + glass highlights
    oc = (0.95, 0.95, 0.95) if not sepia else (0.55, 0.42, 0.30)
    cv2.line(img, (int(cx - tw), int(top)), (int(cx - bw), int(base)), oc, max(2, int(3 * sc)), cv2.LINE_AA)
    cv2.line(img, (int(cx + tw), int(top)), (int(cx + bw), int(base)), oc, max(2, int(3 * sc)), cv2.LINE_AA)
    cv2.ellipse(img, (int(cx), int(base)), (int(bw), int(14 * sc)), 0, 0, 180, oc, max(2, int(3 * sc)), cv2.LINE_AA)
    if not sepia:
        cv2.line(img, (int(cx - tw * 0.72), int(top + 40 * sc)), (int(cx - bw * 0.70), int(base - 50 * sc)), (1.0, 1.0, 1.0), int(6 * sc), cv2.LINE_AA)
    # whipped cream cloud
    wc = (0.98, 0.96, 0.92) if not sepia else (0.80, 0.68, 0.52)
    for k, (dx, dy, rr) in enumerate([(-90, 0, 70), (0, -10, 80), (90, 0, 70), (-45, -60, 65), (45, -60, 65), (0, -115, 58), (0, -165, 34)]):
        cv2.circle(img, (int(cx + dx * sc), int(top + dy * sc)), int(rr * sc), wc, -1, cv2.LINE_AA)
    for k, (dx, dy, rr) in enumerate([(-90, 0, 70), (0, -10, 80), (90, 0, 70), (-45, -60, 65), (45, -60, 65), (0, -115, 58)]):
        cv2.ellipse(img, (int(cx + dx * sc), int(top + dy * sc + rr * sc * 0.35)), (int(rr * sc * 0.8), int(rr * sc * 0.35)), 0, 0, 180,
                    (0.82, 0.78, 0.74) if not sepia else (0.65, 0.54, 0.40), max(1, int(3 * sc)), cv2.LINE_AA)
    # caramel zigzag + sprinkles
    dc = (0.78, 0.45, 0.15) if not sepia else (0.50, 0.36, 0.24)
    zz = [(cx + (-130 + 26 * i) * sc, top + (-40 - 70 * (i % 2) - 20 * np.sin(i * 0.7)) * sc) for i in range(11)]
    cv2.polylines(img, [np.array(zz, np.int32)], False, dc, max(2, int(7 * sc)), cv2.LINE_AA)
    if not sepia:
        for _ in range(40):
            a = rng.uniform(np.pi, 2 * np.pi); d = rng.uniform(0, 130)
            px, py = cx + np.cos(a) * d * sc, top - 40 * sc + np.sin(a) * d * 0.9 * sc
            col = [(0.95, 0.35, 0.50), (0.45, 0.80, 0.40), (1.0, 0.85, 0.30), (0.45, 0.65, 1.0)][rng.integers(4)]
            cv2.ellipse(img, (int(px), int(py)), (int(7 * sc), int(2.5 * sc)), rng.uniform(0, 180), 0, 360, col, -1, cv2.LINE_AA)
    # straw
    sc_col = (0.40, 0.75, 0.55) if not sepia else (0.55, 0.45, 0.35)
    cv2.line(img, (int(cx + 30 * sc), int(top - 60 * sc)), (int(cx + 90 * sc), int(top - 330 * sc)), sc_col, int(18 * sc), cv2.LINE_AA)
    # dome/top rim
    cv2.line(img, (int(cx - tw - 6 * sc), int(top)), (int(cx + tw + 6 * sc), int(top)), oc, max(2, int(4 * sc)), cv2.LINE_AA)

cx, base = 1560, CT + 40
# shadow on counter
sh = np.zeros((H, W), np.float32)
cv2.ellipse(sh, (cx + 30, int(base + 5)), (170, 30), 0, 0, 360, 1.0, -1, cv2.LINE_AA)
img *= (1 - 0.55 * cv2.GaussianBlur(sh, (0, 0), 14))[..., None]
glow += np.exp(-(((X - cx) / 260) ** 2 + ((Y - base + 300) / 420) ** 2))[..., None] * np.array((0.06, 0.04, 0.02))
frappe(img, cx, base, 560, 1.15)

# --- the memory bubble --------------------------------------------------------------------
mx, my, mr = 1790, 1820, 170
bub = np.zeros((H, W), np.float32)
cv2.circle(bub, (mx, my), mr, 1.0, -1, cv2.LINE_AA)
for a in np.linspace(0, 2 * np.pi, 11)[:-1]:
    cv2.circle(bub, (int(mx + np.cos(a) * mr * 0.92), int(my + np.sin(a) * mr * 0.85)), int(mr * 0.32), 1.0, -1, cv2.LINE_AA)
bm = cv2.GaussianBlur(bub, (0, 0), 1.5)[..., None]
img = img * (1 - bm) + np.array((0.98, 0.92, 0.80)) * bm
inner = img.copy()
frappe(inner, mx, my + 120, 210, 0.42, sepia=True)
img = img * (1 - bm) + inner * bm
edge = np.clip(bub - cv2.erode(bub, np.ones((7, 7), np.uint8)), 0, 1)[..., None]
img = img * (1 - edge) + np.array((0.55, 0.38, 0.25)) * edge
# trail of dots from the bubble down to the cup + a little heart
for i, (px, py, rr) in enumerate([(1720, 2060, 24), (1680, 2150, 17), (1650, 2225, 11)]):
    cv2.circle(img, (px, py), rr, (0.98, 0.92, 0.80), -1, cv2.LINE_AA)
    cv2.circle(img, (px, py), rr, (0.55, 0.38, 0.25), 3, cv2.LINE_AA)
def heart(img, x, y, s, col):
    t = np.linspace(0, 2 * np.pi, 120)
    hx = 16 * np.sin(t) ** 3; hy = -(13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))
    cv2.fillPoly(img, [np.stack([x + hx * s, y + hy * s], 1).astype(np.int32)], col, cv2.LINE_AA)
heart(img, mx + 150, my - 170, 3.2, (0.95, 0.35, 0.45))
heart(glow, mx + 150, my - 170, 3.2, (0.5, 0.15, 0.2))
# sparkles around the bubble
for _ in range(30):
    a = rng.uniform(0, 2 * np.pi); d = rng.uniform(mr * 1.2, mr * 1.9)
    px, py = mx + np.cos(a) * d, my + np.sin(a) * d
    cv2.circle(glow, (int(px), int(py)), int(rng.integers(2, 5)), (1.2, 1.0, 0.6), -1, cv2.LINE_AA)

img += glow * 0.6 + cv2.GaussianBlur(glow, (0, 0), 10) * 0.5 + cv2.GaussianBlur(glow, (0, 0), 40) * 0.2
img = 1 - np.exp(-np.clip(img, 0, None) * 2.4)
img = img / (1 - np.exp(-2.4)) * 0.92
img = np.clip(img, 0, 1)
m = np.zeros((H, W), np.float32)
m[max(0, int(cy0) - 60):int(cy1) + 60, max(0, int(cx0) - 60):int(cx1) + 60] = 1
img *= (1 - 0.45 * cv2.GaussianBlur(m, (0, 0), 70))[..., None]
cv.save((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8), sys.argv[1] if len(sys.argv) > 1 else "art.png")
