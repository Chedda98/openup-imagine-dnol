"""WOW (정빈): "AI를 이런 방식으로도 활용할 수 있구나를 느낄 때, 그리고 수많은 바이브 코딩의
결과물들을 마주할 때 경이로움을 느낀다"

Visual: a spiral galaxy whose stars are tiny apps — thousands of little glowing
screens (each a different mini UI: bars, buttons, charts, gradients) swirling in
luminous arms around a bright core. Up close they are individual creations; from
afar they become one vast, awe-inspiring galaxy of things people made with AI.
"""
import os, sys
SKILL = os.environ.get("WOW_SKILL", "")
sys.path.insert(0, os.path.join(SKILL, "scripts"))
from wowlib import Canvas
import numpy as np, cv2

cv = Canvas(scale=0.5, seed=20261121 + 19)
rng = cv.rng
X, Y = cv.grid()
W, H = cv.W, cv.H
cx0, cy0, cx1, cy1 = cv.credits
gx, gy = 1640.0, 2380.0
TILT, ROT = 0.55, np.radians(-24)

def to_screen(rr, aa):
    x, y = rr * np.cos(aa), rr * np.sin(aa) * TILT
    c, s = np.cos(ROT), np.sin(ROT)
    return gx + c * x - s * y, gy + s * x + c * y

# --- deep space + nebula --------------------------------------------------------------------
hdr = cv.colorize(cv.fbm(5, 2), [(0, (0.002, 0.003, 0.012)), (0.6, (0.02, 0.012, 0.05)), (1, (0.05, 0.02, 0.09))])
neb = cv.fbm(5, 3) ** 3
hdr += neb[..., None] * np.array((0.10, 0.04, 0.16)) + (cv.fbm(4, 4) ** 4)[..., None] * np.array((0.0, 0.08, 0.10))
hdr = cv.stars(hdr, n=2500, color=(0.8, 0.85, 1.0), max_bright=0.7, where=cv.mask + 0.01)

# --- galaxy glow: core + arms (soft) ----------------------------------------------------------
# inverse-map pixels into galaxy plane
c, s = np.cos(-ROT), np.sin(-ROT)
dx, dy = X - gx, Y - gy
px, py = c * dx - s * dy, (s * dx + c * dy) / TILT
R = np.hypot(px, py); A = np.arctan2(py, px)
arm = (0.5 + 0.5 * np.cos(2 * (A - np.log(R + 40) * 2.2))) ** 3
disk = np.exp(-R / 650)
hdr += (arm * disk * 0.7 + disk * 0.06)[..., None] * np.array((0.55, 0.45, 0.85))
hdr += np.exp(-(R / 120) ** 1.5)[..., None] * np.array((1.6, 1.3, 1.0))
dust = (0.5 + 0.5 * np.cos(2 * (A - np.log(R + 40) * 2.2) + 0.9)) ** 6 * np.exp(-R / 700) * (R > 150)
hdr *= (1 - 0.5 * dust)[..., None]

# --- the apps: thousands of tiny screens riding the arms ----------------------------------
PAL = [(0.35, 0.65, 1.0), (1.0, 0.45, 0.70), (0.45, 1.0, 0.75), (1.0, 0.78, 0.35),
       (0.70, 0.50, 1.0), (0.30, 0.95, 1.0), (1.0, 0.55, 0.40)]

def app(img, x, y, w, h, col, b, rr):
    col = np.array(col); bg = col * 0.18 * b
    cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), tuple(map(float, bg)), -1)
    cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), tuple(map(float, col * 0.9 * b)), 1 if w < 40 else 2, cv2.LINE_AA)
    if w < 16:
        return
    bar = max(2, int(h * 0.14))
    cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + bar)), tuple(map(float, col * 0.8 * b)), -1)
    kind = rr.integers(4)
    pad = w * 0.12
    if kind == 0:                                     # bar chart
        n = 5
        for i in range(n):
            bh = (h - bar - 2 * pad) * rr.uniform(0.2, 1.0)
            x0 = x + pad + i * (w - 2 * pad) / n
            cv2.rectangle(img, (int(x0), int(y + h - pad - bh)), (int(x0 + (w - 2 * pad) / n * 0.6), int(y + h - pad)),
                          tuple(map(float, np.array(PAL[(i + 2) % 7]) * b)), -1)
    elif kind == 1:                                   # text lines + button
        for i in range(3):
            ly = y + bar + pad + i * h * 0.16
            cv2.line(img, (int(x + pad), int(ly)), (int(x + pad + (w - 2 * pad) * rr.uniform(0.4, 1)), int(ly)),
                     tuple(map(float, np.ones(3) * 0.6 * b)), 1, cv2.LINE_AA)
        cv2.rectangle(img, (int(x + pad), int(y + h - pad - h * 0.16)), (int(x + w * 0.55), int(y + h - pad)),
                      tuple(map(float, col * 1.3 * b)), -1)
    elif kind == 2:                                   # avatar / circle card
        cv2.circle(img, (int(x + w / 2), int(y + bar + (h - bar) * 0.42)), int(min(w, h) * 0.2),
                   tuple(map(float, np.array(PAL[rr.integers(7)]) * 1.2 * b)), -1, cv2.LINE_AA)
        cv2.line(img, (int(x + pad), int(y + h - pad)), (int(x + w - pad), int(y + h - pad)),
                 tuple(map(float, np.ones(3) * 0.6 * b)), 1, cv2.LINE_AA)
    else:                                             # line chart
        pts = [(x + pad + i * (w - 2 * pad) / 6, y + h - pad - (h - bar - 2 * pad) * rr.uniform(0.1, 1)) for i in range(7)]
        cv2.polylines(img, [np.array(pts, np.int32)], False, tuple(map(float, col * 1.5 * b)), 1 if w < 50 else 2, cv2.LINE_AA)

apps = []
for _ in range(4200):
    rr = rng.exponential(520) + 80
    a0 = rng.integers(2) * np.pi + np.log(rr + 40) * 2.2 + rng.normal(0, 0.13 + 30 / rr)
    x, y = to_screen(rr, a0)
    if not (0 <= x < W and 0 <= y < H) or cv.mask[int(y), int(x)] < 0.3:
        continue
    w = rng.uniform(5, 15) * (0.6 + 1.2 * min(rr / 1000, 1))
    apps.append((w, x, y, rr))
# a scatter of larger "close-up" apps drifting in the foreground
for _ in range(26):
    x, y = rng.uniform(400, W), rng.uniform(2500, H)
    if cv.mask[int(min(y, H - 1)), int(min(x, W - 1))] < 0.5:
        continue
    apps.append((rng.uniform(70, 130), x, y, 900.0))
for w, x, y, rr in sorted(apps):
    if cx0 - 50 < x < cx1 + 50 and cy0 - 50 < y < cy1 + 50:
        continue
    b = 0.6 + 1.4 * np.exp(-rr / 500)
    h = w * rng.choice([0.7, 1.6, 1.0])
    app(hdr, x - w / 2, y - h / 2, w, h, PAL[rng.integers(7)], b, rng)

# --- tone map -------------------------------------------------------------------------------
hdr = hdr + 0.35 * cv2.GaussianBlur(hdr, (0, 0), 10) + 0.25 * cv2.GaussianBlur(hdr, (0, 0), 50)
img = 1 - np.exp(-hdr * 1.5)
m = np.zeros((H, W), np.float32)
m[max(0, int(cy0) - 60):int(cy1) + 60, max(0, int(cx0) - 60):int(cx1) + 60] = 1
img *= (1 - 0.4 * cv2.GaussianBlur(m, (0, 0), 70))[..., None]
cv.save((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8), sys.argv[1] if len(sys.argv) > 1 else "art.png")
