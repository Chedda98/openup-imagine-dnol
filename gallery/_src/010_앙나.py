"""WOW (앙나): "첫 조카를 봤을 때 깨물어주고 싶은 귀여움을 느낌."

Visual (no person depicted — the feeling only): warm, milky afternoon light; a
cluster of soft, squishy mochi-like blobs with blush-pink cheeks glowing in the
middle; pastel little stars (sky blue, butter yellow, mint, coral) drifting around
like a baby-clothes print; a tiny green rattle, small hearts and gentle sparkles.
"""
import os, sys
SKILL = os.environ.get("WOW_SKILL", "")
sys.path.insert(0, os.path.join(SKILL, "scripts"))
from wowlib import Canvas
import numpy as np, cv2

cv = Canvas(scale=0.5, seed=20261121 + 10)
rng = cv.rng
X, Y = cv.grid()
W, H = cv.W, cv.H
fx, fy = cv.focus[0] - 60, cv.focus[1] + 150
cx0, cy0, cx1, cy1 = cv.credits

# --- warm milky light (display-space colours 0..1) -------------------------------------
img = cv.colorize(np.clip((Y - 900) / 2600, 0, 1),
                  [(0, (0.93, 0.70, 0.62)), (0.45, (0.88, 0.60, 0.60)), (1, (0.72, 0.48, 0.58))])
img = img * (0.95 + 0.08 * cv.fbm(3, 2))[..., None]
img = cv.glow_blob(img, fx - 200, fy - 500, 900, (0.10, 0.08, 0.05), power=1.5)   # sunlight
img = np.clip(img, 0, 1)


def soft_blob(img, x, y, rx, ry, col, blush=False, face=False):
    """a matte, squishy mochi: soft top light, gentle rim, contact shadow"""
    x0, x1 = int(max(0, x - rx - 40)), int(min(W, x + rx + 40))
    y0, y1 = int(max(0, y - ry - 40)), int(min(H, y + ry + 60))
    if x1 <= x0 or y1 <= y0:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    nx, ny = (xx - x) / rx, (yy - y) / ry
    d = np.sqrt(nx * nx + ny * ny)
    inside = np.clip((1 - d) * min(rx, ry) * 0.5, 0, 1)
    shadow = np.exp(-((xx - x) / (rx * 0.9)) ** 2 - ((yy - (y + ry * 0.95)) / (ry * 0.18)) ** 2) * 0.25
    light = np.clip(0.92 + 0.22 * (-ny * 0.8 - nx * 0.3) * np.sqrt(np.clip(1 - d * d, 0, 1)), 0.55, 1.1)
    sheen = np.exp(-(((xx - (x - rx * 0.35)) / (rx * 0.28)) ** 2 + ((yy - (y - ry * 0.45)) / (ry * 0.16)) ** 2)) * 0.25
    c = np.array(col, np.float32) * light[..., None] + sheen[..., None]
    patch = img[y0:y1, x0:x1]
    patch *= (1 - shadow * (1 - inside))[..., None]
    patch[:] = patch * (1 - inside[..., None]) + c * inside[..., None]
    if blush:
        for sx in (-1, 1):
            b = np.exp(-(((xx - (x + sx * rx * 0.48)) / (rx * 0.2)) ** 2 + ((yy - (y + ry * 0.15)) / (ry * 0.13)) ** 2))
            patch[:] = patch * (1 - 0.55 * b * inside)[..., None] + np.array((1.0, 0.55, 0.60)) * (0.55 * b * inside)[..., None]
    if face:
        ink = (0.30, 0.18, 0.18)
        for sx in (-1, 1):
            cv2.ellipse(img, (int(x + sx * rx * 0.28), int(y - ry * 0.02)), (max(2, int(rx * 0.09)), max(1, int(ry * 0.05))),
                        0, 200, 340, ink, max(2, int(rx * 0.035)), cv2.LINE_AA)       # happy closed eyes
        cv2.ellipse(img, (int(x), int(y + ry * 0.18)), (max(2, int(rx * 0.08)), max(2, int(ry * 0.07))),
                    0, 10, 170, ink, max(2, int(rx * 0.03)), cv2.LINE_AA)               # tiny smile


# --- the mochi cluster ------------------------------------------------------------------
MOCHI = [(1.0, 0.92, 0.86), (1.0, 0.84, 0.80), (0.99, 0.95, 0.90), (1.0, 0.88, 0.76)]
blobs = [(-30, 40, 260, 215, 0, True, True), (-300, 210, 150, 125, 1, True, False), (250, 230, 175, 140, 2, True, True),
         (60, -230, 120, 100, 3, True, False), (-210, -120, 95, 80, 2, False, False), (300, -90, 85, 72, 0, True, False),
         (-60, 380, 115, 92, 3, False, False), (-420, -10, 70, 58, 1, False, False)]
K = 1.4
for dx, dy, rx, ry, ci, blush, face in sorted(blobs, key=lambda b: b[1]):
    soft_blob(img, fx - 60 + dx * K, fy - 60 + dy * K, rx * K, ry * K, MOCHI[ci], blush, face)


# --- pastel star print drifting around ----------------------------------------------------
def star(img, x, y, R, rot, col):
    pts = []
    for k in range(10):
        r_ = R if k % 2 == 0 else R * 0.48
        a = rot + k * np.pi / 5 - np.pi / 2
        pts.append([x + r_ * np.cos(a), y + r_ * np.sin(a)])
    lay = np.zeros((H, W), np.float32)
    cv2.fillPoly(lay, [np.array(pts, np.int32)], 1.0, cv2.LINE_AA)
    return lay


STAR_COLS = [(0.55, 0.78, 0.98), (1.0, 0.86, 0.40), (0.55, 0.90, 0.78), (1.0, 0.62, 0.52), (0.78, 0.70, 0.98)]
w = (cv.mask * (1 - np.exp(-(np.hypot(X - fx, Y - fy) / 420) ** 2)) + 1e-6).ravel(); w /= w.sum()
stars_layer = np.zeros_like(img); cover = np.zeros((H, W), np.float32)
for idx in rng.choice(W * H, size=60, p=w):
    y, x = divmod(int(idx), W)
    if cx0 - 70 < x < cx1 + 70:
        continue
    R = rng.uniform(14, 40)
    lay = star(img, x, y, R, rng.uniform(0, np.pi), None)
    lay = cv2.GaussianBlur(lay, (0, 0), R * 0.08 + 0.6)      # soft, rounded corners
    col = np.array(STAR_COLS[rng.integers(len(STAR_COLS))], np.float32)
    img = img * (1 - lay[..., None]) + col * lay[..., None]

# --- tiny hearts ------------------------------------------------------------------------
for _ in range(14):
    a = rng.uniform(0, 2 * np.pi); d = rng.uniform(380, 900)
    x, y = fx + np.cos(a) * d, fy + np.sin(a) * d * 1.2
    if cx0 - 60 < x < cx1 + 60 or not (0 <= x < W and 0 <= y < H) or cv.mask[int(y), int(x)] < 0.4:
        continue
    s = rng.uniform(10, 22); col = (1.0, 0.45, 0.58)
    cv2.circle(img, (int(x - s * 0.5), int(y)), int(s * 0.6), col, -1, cv2.LINE_AA)
    cv2.circle(img, (int(x + s * 0.5), int(y)), int(s * 0.6), col, -1, cv2.LINE_AA)
    tri = np.array([[x - s * 1.08, y + s * 0.2], [x + s * 1.08, y + s * 0.2], [x, y + s * 1.35]], np.int32)
    cv2.fillPoly(img, [tri], col, cv2.LINE_AA)

# --- a tiny green rattle ------------------------------------------------------------------
rx_, ry_ = fx + 300, fy + 640
cv2.ellipse(img, (int(rx_ - 95), int(ry_ + 85)), (48, 34), 40, 0, 360, (1.0, 0.80, 0.45), 14, cv2.LINE_AA)   # ring handle
soft_blob(img, rx_, ry_, 70, 70, (0.32, 0.80, 0.48))

# --- gentle sparkles ---------------------------------------------------------------------
hdr = np.zeros_like(img)
hdr = cv.stars(hdr, n=900, color=(1.0, 0.95, 0.85), max_bright=1.0, where=np.exp(-(np.hypot(X - fx, Y - fy) / 800) ** 2) + 0.05)
img = np.clip(img + cv2.GaussianBlur(hdr, (0, 0), 1.0) * 0.8, 0, 1)

# --- keep the credits column readable --------------------------------------------------------
m = np.zeros((H, W), np.float32)
m[max(0, int(cy0) - 60):int(cy1) + 60, max(0, int(cx0) - 60):int(cx1) + 60] = 1
m = cv2.GaussianBlur(m, (0, 0), 110)
img *= (1 - 0.25 * m)[..., None]
cv.save((img * 255 + 0.5).astype(np.uint8), sys.argv[1] if len(sys.argv) > 1 else "art.png")
