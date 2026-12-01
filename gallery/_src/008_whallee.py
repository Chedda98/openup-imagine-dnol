"""WOW (whallee): "평일 낮 시간에 바라본 가을 풍경과 하늘, 사진보다 더 진짜 같은 그림,
그림보다 더 감각적인 사진, 귀여운 강아지."

Visual: a weekday-afternoon autumn landscape — deep clear blue sky with soft clouds,
rolling hills of ginkgo yellow, maple red and orange — rendered as a painting
(directional brush strokes). A tilted polaroid in the middle shows the same scene
crisp and photographic: painting and photo mirroring each other. On the front hill
a small cute puppy sits with its back to us, looking up at the sky.
"""
import os, sys
SKILL = os.environ.get("WOW_SKILL", "")
sys.path.insert(0, os.path.join(SKILL, "scripts"))
from wowlib import Canvas
import numpy as np, cv2

cv = Canvas(scale=0.5, seed=20261121 + 8)
rng = cv.rng
X, Y = cv.grid()
W, H = cv.W, cv.H

# =============== 1. the scene in plain colours (display space 0..1) ===================
hz = 2330
sky_t = np.clip((hz - Y) / 1900, 0, 1)
scene = cv.colorize(sky_t, [(0, (1.00, 0.80, 0.86)), (0.2, (0.92, 0.74, 0.90)),
                            (0.45, (0.60, 0.70, 0.95)), (1, (0.32, 0.46, 0.82))])
cl = np.clip(cv.fbm(5, 3) * 2.0 - 1.05, 0, 1) * np.exp(-((Y - (hz - 650)) / 500) ** 2)   # soft clouds
scene = scene * (1 - 0.85 * cl[..., None]) + np.array((1.0, 0.90, 0.93)) * 0.85 * cl[..., None]
scene = cv.glow_blob(scene, 900, 1250, 500, (0.08, 0.03, 0.05), power=1.6)       # afternoon glow

n1, n2 = cv.fbm(3, 3), cv.fbm(3, 4)
back = hz + np.sin(X / 380 + 1) * 55 + (n1 - 0.5) * 120              # far hill line
front = hz + 520 + np.sin(X / 520 + 2.4) * 70 + (n2 - 0.5) * 110      # near hill line
tree_col = cv.colorize(cv.fbm(4, 9), [(0.0, (0.48, 0.24, 0.62)), (0.3, (0.86, 0.36, 0.60)),
                                      (0.6, (0.96, 0.58, 0.72)), (1.0, (0.62, 0.44, 0.86))])
shade = 0.75 + 0.35 * cv.fbm(5, 25)
far = (Y >= back) & (Y < front)
scene = np.where(far[..., None], tree_col * shade[..., None] * (0.80 + 0.2 * np.clip((Y - back) / 400, 0, 1))[..., None], scene)
# a row of rounded tree crowns on the far hill
for x in np.arange(-40, W + 40, 70):
    by = np.interp(x, X[0], back[int(hz), :]) if False else back[min(H - 1, int(hz)), int(np.clip(x, 0, W - 1))]
    rad = int(rng.integers(45, 95))
    col = tuple(float(c) for c in tree_col[int(min(H - 1, by)), int(np.clip(x, 0, W - 1))] * rng.uniform(0.85, 1.1))
    cv2.circle(scene, (int(x), int(by - rad * 0.4)), rad, col, -1, cv2.LINE_AA)
near = Y >= front
grass = cv.colorize(cv.fbm(4, 6), [(0, (0.40, 0.30, 0.62)), (0.5, (0.52, 0.38, 0.70)), (1, (0.36, 0.34, 0.66))])
scene = np.where(near[..., None], grass * (0.85 + 0.3 * cv.fbm(5, 40))[..., None], scene)
scene = np.clip(scene, 0, 1).astype(np.float32)

# =============== 2. painterly version: strokes that carry the scene colours ===========
angle = cv.noise_field(0.35) + np.where(Y < hz, 0.0, 0.25)
acc = cv.flow_particles(np.zeros_like(scene), angle, n=60000, steps=26, step=1.6,
                        color_field=scene, intensity=1.0)
cov = cv.flow_particles(np.zeros_like(scene), angle, n=60000, steps=26, step=1.6,
                        color=(1, 1, 1), intensity=1.0)
cv.rng = np.random.default_rng(20261121 + 8)                    # (same seeds -> same strokes)
paint = acc / np.clip(cov, 1e-3, None)
paint = np.where(cov > 0.5, paint, scene)
paint = cv2.GaussianBlur(paint, (0, 0), 1.2)
canvas_tex = 0.94 + 0.08 * cv.fbm(5, 120)[..., None]             # canvas weave
paint = np.clip(paint * canvas_tex, 0, 1)

# =============== 3. the polaroid: same scene, crisp ==========================================
img = paint.copy()
pcx, pcy, pw, ph, rot = 1430, 2560, 560, 520, -7.0
M = cv2.getRotationMatrix2D((pcx, pcy), rot, 1.0)
corners = lambda w, h: cv2.transform(np.array([[[pcx - w / 2, pcy - h / 2], [pcx + w / 2, pcy - h / 2],
                                                 [pcx + w / 2, pcy + h / 2], [pcx - w / 2, pcy + h / 2]]], np.float32), M)[0]
shadow = np.zeros((H, W), np.float32)
cv2.fillPoly(shadow, [(corners(pw + 60, ph + 150) + [14, 22]).astype(np.int32)], 1.0)
shadow = cv2.GaussianBlur(shadow, (0, 0), 18)
img *= (1 - 0.45 * shadow)[..., None]
frame = np.zeros((H, W), np.uint8)
cv2.fillPoly(frame, [(corners(pw + 60, ph + 150) + [0, 45 * 0]).astype(np.int32)], 1)
img = np.where(frame[..., None] > 0, np.array((0.97, 0.96, 0.93), np.float32), img)
photo = np.zeros((H, W), np.uint8)
win = corners(pw, ph).copy(); win[:, 1] -= 0
# shift the window up inside the frame so the thicker polaroid margin is at the bottom
up = cv2.transform(np.array([[[0, -45]]], np.float32), np.hstack([M[:, :2], [[0], [0]]]))[0][0]
cv2.fillPoly(photo, [(win + up).astype(np.int32)], 1)
crisp = np.clip((scene - 0.5) * 1.12 + 0.5, 0, 1)                    # a touch more contrast, sharp
shot = cv2.resize(crisp[1500:2900, 500:1900], (pw, ph), interpolation=cv2.INTER_AREA)   # the whole view, framed
dst = (win + up).astype(np.float32)
A = cv2.getAffineTransform(np.float32([[0, 0], [pw, 0], [0, ph]]), np.float32([dst[0], dst[1], dst[3]]))
shot_c = cv2.warpAffine(shot, A, (W, H), flags=cv2.INTER_LINEAR)
img = np.where(photo[..., None] > 0, shot_c, img)

# =============== 4. the Coton de Tulear: fluffy white body, black head, short legs, black patches
dx, dy, s = 1010, int(front[min(H - 1, int(hz + 520)), 1010]) + 260, 2.4
WHITE, BLACK = (0.99, 0.98, 0.97), (0.07, 0.06, 0.08)
pp = lambda x, y: (int(dx + x * s), int(dy + y * s))
fluff_rng = np.random.default_rng(7)

def fluffy(c, ax, ang, col, puff=6, n=40, layer=None):
    """an ellipse with a cotton-ball fringe"""
    tgt = img if layer is None else layer
    cv2.ellipse(tgt, pp(*c), (int(ax[0] * s), int(ax[1] * s)), ang, 0, 360, col, -1, cv2.LINE_AA)
    a0 = np.deg2rad(ang)
    for t in np.linspace(0, 2 * np.pi, n, endpoint=False):
        ex, ey = ax[0] * np.cos(t), ax[1] * np.sin(t)
        x = c[0] + ex * np.cos(a0) - ey * np.sin(a0); y = c[1] + ex * np.sin(a0) + ey * np.cos(a0)
        cv2.circle(tgt, pp(x, y), int(puff * s * fluff_rng.uniform(0.7, 1.2)), col, -1, cv2.LINE_AA)

cv2.ellipse(img, pp(0, 40), (int(70 * s), int(9 * s)), 0, 0, 360, (0.26, 0.18, 0.40), -1, cv2.LINE_AA)  # shadow
for lx in (-40, -22, 26, 44):                                   # short stubby legs
    fluffy((lx, 26), (8, 13), 0, WHITE, puff=4, n=14)
fluffy((-58, -28), (9, 20), -35, WHITE, puff=6, n=18)           # plumed tail curled up
fluffy((0, 0), (58, 28), -4, WHITE, puff=7, n=46)               # body
# black patches (spotted coat)
for (px_, py_, rx, ry) in ((-24, -8, 14, 9), (12, 6, 10, 7), (32, -12, 8, 6), (-6, 14, 7, 5)):
    fluffy((px_, py_), (rx, ry), fluff_rng.uniform(-30, 30), BLACK, puff=3, n=12)
fluffy((60, -30), (16, 20), -10, BLACK, puff=5, n=22)           # neck into the black head
fluffy((70, -50), (24, 22), 0, BLACK, puff=6, n=30)             # head (black)
fluffy((96, -66), (19, 10), -35, BLACK, puff=4, n=18)           # muzzle, tilted up to the sky
fluffy((56, -40), (9, 18), 15, BLACK, puff=4, n=16)             # floppy ear
cv2.circle(img, pp(112, -78), int(4.5 * s), (0.02, 0.02, 0.02), -1, cv2.LINE_AA)                     # nose
cv2.circle(img, pp(80, -58), int(3 * s), (0.30, 0.22, 0.20), -1, cv2.LINE_AA)                      # eye
cv2.circle(img, pp(81, -59), max(1, int(1 * s)), (1, 1, 1), -1, cv2.LINE_AA)                       # eye sparkle
for sx_ in (-1, 1):                                             # little pink bow on top of the head
    tri = np.array([pp(64, -76), pp(64 + 11 * sx_, -84), pp(64 + 11 * sx_, -68)], np.int32)
    cv2.fillPoly(img, [tri], (1.0, 0.55, 0.72), cv2.LINE_AA)
cv2.circle(img, pp(64, -76), int(3 * s), (1.0, 0.45, 0.65), -1, cv2.LINE_AA)
cv2.ellipse(img, pp(66, -78), (int(6 * s), int(3 * s)), -20, 0, 360, (0.35, 0.33, 0.38), -1, cv2.LINE_AA)  # sheen on head
img = np.clip(img, 0, 1)

# =============== 5. out (keep the credits column readable) ===================================
cx0, cy0, cx1, cy1 = [int(v) for v in cv.credits]
m = np.zeros((H, W), np.float32)
m[max(0, cy0 - 60):cy1 + 60, max(0, cx0 - 60):cx1 + 60] = 1
m = cv2.GaussianBlur(m, (0, 0), 60)
img *= (1 - 0.3 * m)[..., None]
cv.save((img * 255 + 0.5).astype(np.uint8), sys.argv[1] if len(sys.argv) > 1 else "art.png")
