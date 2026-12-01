"""WOW (ian): "대자연을 마주했을 때 — 꽃, 풀, 나무… 제주 곶자왈에서 자연의 신비로움을 느낀 순간"

Visual: inside Gotjawal — a dim, humid evergreen forest growing straight out of
black lava rock. Moss-covered basalt boulders, a twisting trunk whose roots crawl
over the stones, layered ferns in the foreground, misty depth with far trunks,
and shafts of green-gold light slanting through the canopy, catching floating
spores and a few tiny wildflowers.
"""
import os, sys
SKILL = os.environ.get("WOW_SKILL", "")
sys.path.insert(0, os.path.join(SKILL, "scripts"))
from wowlib import Canvas
import numpy as np, cv2

cv = Canvas(scale=0.5, seed=20261121 + 25)
rng = cv.rng
X, Y = cv.grid()
W, H = cv.W, cv.H
cx0, cy0, cx1, cy1 = cv.credits
LX, LY = 2300.0, 700.0                         # light source (upper right)

# --- misty depth -----------------------------------------------------------------------------
v = np.clip((Y - 800) / 2600, 0, 1)[..., None]
img = np.array((0.30, 0.42, 0.28)) * (1 - v) + np.array((0.08, 0.13, 0.07)) * v
img += np.exp(-(((X - 2100) / 700) ** 2 + ((Y - 1000) / 700) ** 2))[..., None] * np.array((0.35, 0.40, 0.22))
img += (cv.fbm(5, 3) - 0.5)[..., None] * 0.06

def fogmix(img, col, depth):        # depth 0 near .. 1 far
    fogc = np.array((0.42, 0.52, 0.38))
    return np.array(col) * (1 - depth) + fogc * depth

# far trunks (several depth layers)
for layer, (n, dep, wmin, wmax) in enumerate([(26, 0.75, 6, 14), (18, 0.55, 10, 22), (10, 0.35, 16, 34)]):
    for _ in range(n):
        x = rng.uniform(400, W); w = rng.uniform(wmin, wmax)
        bend = rng.normal(0, 40)
        pts = np.array([[x + bend * np.sin(t * 3 + layer) , 700 + t * 2400] for t in np.linspace(0, 1, 20)], np.int32)
        col = fogmix((0.06, 0.07, 0.05), None, dep) if False else tuple(map(float, np.array((0.06, 0.07, 0.05)) * (1 - dep) + np.array((0.36, 0.46, 0.33)) * dep))
        cv2.polylines(img, [pts], False, col, int(w), cv2.LINE_AA)
    img = img * 0.97 + np.array((0.40, 0.50, 0.36)) * 0.03 * (1 - v)       # mist between layers
# distant canopy leaf clusters with light peeking through
can = np.zeros((H, W), np.float32)
for _ in range(900):
    x, y = rng.uniform(1500, W), rng.uniform(700, 1500)
    cv2.ellipse(can, (int(x), int(y)), (int(rng.uniform(8, 22)), int(rng.uniform(4, 10))), rng.uniform(0, 180), 0, 360, 1.0, -1, cv2.LINE_AA)
can = cv2.GaussianBlur(can, (0, 0), 1.2)[..., None]
img = img * (1 - 0.8 * can) + np.array((0.08, 0.16, 0.06)) * 0.8 * can

# --- light shafts ------------------------------------------------------------------------------
r, th = cv.polar(LX, LY)
shafts = (0.5 + 0.5 * np.cos(th * 26 + cv.fbm(2, 2) * 5)) ** 6 * np.exp(-r / 2200)
shafts *= (0.6 + 0.4 * cv.fbm(3, 3))
rays = shafts[..., None] * np.array((0.38, 0.42, 0.22)) * np.clip(r / 500, 0, 1)[..., None]

# --- mossy lava boulders --------------------------------------------------------------------
L = np.array([0.55, -0.75, 0.40]); L /= np.linalg.norm(L)
moss_noise = cv.fbm(5, 10)
rough_noise = cv.fbm(4, 60)
def boulder(img, x, y, rx, ry, seed):
    r_ = np.random.default_rng(seed)
    x0, y0, x1, y1 = int(max(0, x - rx * 1.2)), int(max(0, y - ry * 1.3)), int(min(W, x + rx * 1.2)), int(min(H, y + ry * 1.2))
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    nx, ny = (xx - x) / rx, (yy - y) / ry
    ang = np.arctan2(ny, nx); ph = r_.uniform(0, 6, 3)
    rad = 1 + 0.10 * np.sin(2 * ang + ph[0]) + 0.06 * np.sin(5 * ang + ph[1]) + 0.03 * np.sin(11 * ang + ph[2])
    nx, ny = nx / rad, ny / rad
    d2 = nx * nx + ny * ny
    nz = np.sqrt(np.clip(1 - d2, 0, 1))
    bump = moss_noise[y0:y1, x0:x1]
    fine = rough_noise[y0:y1, x0:x1]
    gx_ = cv2.Sobel(fine, cv2.CV_32F, 1, 0, ksize=3) * 6; gy_ = cv2.Sobel(fine, cv2.CV_32F, 0, 1, ksize=3) * 6
    n = np.stack([nx + (bump - 0.5) * 0.8 + gx_, ny + (bump - 0.5) * 0.8 + gy_, nz], -1); n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-6
    diff = np.clip(n @ L, 0, 1)
    tone = np.array((0.11, 0.10, 0.10)) + (bump[..., None] - 0.5) * np.array((0.06, 0.03, 0.02))   # grey with a hint of red scoria
    rock = tone * (0.35 + 1.3 * diff)[..., None] + (fine[..., None] - 0.5) * 0.07
    # vesicles: many gas holes, dark inside with a lit lower lip
    pits = np.zeros(xx.shape, np.float32)
    area = (x1 - x0) * (y1 - y0)
    for _ in range(int(area / 700)):
        px_, py_ = r_.uniform(0, x1 - x0), r_.uniform(0, y1 - y0)
        pr = r_.choice([2, 3, 3, 4, 5, 6, 8, 11])
        cv2.ellipse(pits, (int(px_), int(py_)), (int(pr), max(1, int(pr * r_.uniform(0.6, 1.0)))), r_.uniform(0, 180), 0, 360, 1.0, -1, cv2.LINE_AA)
    lip = np.clip(np.roll(np.roll(pits, -3, 0), 2, 1) - pits, 0, 1)
    rock = rock * (1 - 0.85 * pits[..., None]) + lip[..., None] * 0.10
    mossamt = np.clip((-ny * 1.3 + 0.05) + (bump - 0.5) * 2.0, 0, 1)
    moss = np.array((0.15, 0.30, 0.07)) * (0.40 + 0.9 * diff)[..., None] + (bump[..., None] - 0.5) * np.array((0.10, 0.12, 0.02)) + (fine[..., None] - 0.5) * np.array((0.08, 0.12, 0.03))
    col = rock * (1 - mossamt[..., None]) + moss * mossamt[..., None]
    col *= (1 - 0.45 * np.clip(ny, 0, 1) ** 2)[..., None]
    a = np.clip((1 - np.sqrt(d2)) * min(rx, ry) * 0.5, 0, 1)[..., None]
    p = img[y0:y1, x0:x1]
    p[:] = p * (1 - a) + col * a

for i, (x, y, rx, ry) in enumerate([(1150, 2900, 330, 200), (1950, 2820, 380, 240), (1550, 3080, 420, 230),
                                     (2250, 3150, 260, 180), (900, 3250, 300, 170), (1600, 2650, 200, 120)]):
    boulder(img, x, y, rx, ry, seed=i + 3)

# --- the twisting tree, roots crawling over the rock ----------------------------------------
def bez(P, t):
    t = np.asarray(t)[:, None]; n = len(P) - 1
    from math import comb
    return sum(comb(n, k) * (1 - t) ** (n - k) * t ** k * P[k] for k in range(n + 1))
trunk = bez(np.array([[1640, 2620], [1560, 2200], [1800, 1800], [1620, 1350], [1720, 700]], np.float32), np.linspace(0, 1, 300))
bark = np.zeros_like(img)
for i in range(len(trunk) - 1):
    t = i / len(trunk)
    w = int(130 - 70 * t)
    cv2.line(img, tuple(trunk[i].astype(int)), tuple(trunk[i + 1].astype(int)), (0.10, 0.09, 0.07), w, cv2.LINE_AA)
# bark streaks + moss on the trunk's lit side
for k in range(-5, 6):
    off = k * 10
    pts = (trunk + np.array([off, 0])).astype(np.int32)
    cv2.polylines(img, [pts], False, (0.16, 0.14, 0.10) if k % 2 else (0.05, 0.05, 0.04), 2, cv2.LINE_AA)
moss_tr = (trunk + np.array([40, 0])).astype(np.int32)
cv2.polylines(img, [moss_tr[:180]], False, (0.24, 0.40, 0.12), 14, cv2.LINE_AA)
# roots
for k in range(9):
    a0 = rng.uniform(-0.2, np.pi + 0.2)
    P = np.array([[1640 + rng.normal(0, 20), 2600],
                  [1640 + np.cos(a0) * 200, 2620 + abs(np.sin(a0)) * 40 + rng.normal(0, 30)],
                  [1640 + np.cos(a0) * 420, 2720 + rng.uniform(0, 160)],
                  [1640 + np.cos(a0) * rng.uniform(500, 700), 2800 + rng.uniform(50, 350)]], np.float32)
    pts = bez(P, np.linspace(0, 1, 120))
    for i in range(len(pts) - 1):
        w = max(2, int(26 * (1 - i / len(pts)) ** 1.2))
        cv2.line(img, tuple(pts[i].astype(int)), tuple(pts[i + 1].astype(int)), (0.11, 0.10, 0.07), w, cv2.LINE_AA)
    cv2.polylines(img, [(pts[:60] + np.array([0, -6])).astype(np.int32)], False, (0.25, 0.42, 0.12), 5, cv2.LINE_AA)
# a branch with leaves reaching into the light
br = bez(np.array([[1690, 1500], [1850, 1380], [1950, 1300], [2050, 1150]], np.float32), np.linspace(0, 1, 80))
cv2.polylines(img, [br.astype(np.int32)], False, (0.10, 0.09, 0.07), 16, cv2.LINE_AA)
leaves = np.zeros_like(img)
for _ in range(260):
    p = br[rng.integers(20, 80)] + rng.normal(0, 70, 2)
    lit = rng.uniform(0.6, 1.3)
    cv2.ellipse(leaves, (int(p[0]), int(p[1])), (int(rng.uniform(12, 22)), int(rng.uniform(5, 9))), rng.uniform(0, 180), 0, 360,
                tuple(map(float, np.array((0.18, 0.38, 0.10)) * lit)), -1, cv2.LINE_AA)
lm = (leaves.sum(-1) > 0).astype(np.float32)[..., None]
img = img * (1 - lm) + leaves * lm

# --- ferns in the foreground ----------------------------------------------------------------
def fern(img, x, y, length, ang, curl, col, seed):
    """bipinnate fern frond: rachis -> pinnae (curving toward the tip) -> lobed pinnules"""
    r_ = np.random.default_rng(seed)
    n = 80
    pts = []; a = ang; px, py = x, y
    for i in range(n):
        pts.append((px, py))
        px += np.cos(a) * length / n; py += np.sin(a) * length / n
        a += curl / n * (0.5 + 1.2 * i / n)          # tip curls more
    pts = np.array(pts)
    col = np.array(col)
    # rachis (stipe darker near the base)
    for i in range(n - 1):
        w = max(1, int(7 * (1 - i / n)))
        cv2.line(img, tuple(pts[i].astype(int)), tuple(pts[i + 1].astype(int)), tuple(map(float, col * 0.55)), w, cv2.LINE_AA)
    n_p = 22
    for j in range(n_p):
        t = 0.12 + 0.86 * j / n_p                       # bare stipe at the base
        i = int(t * (n - 2))
        d = pts[i + 1] - pts[i]; base_a = np.arctan2(d[1], d[0])
        # pinna length: longest in lower-middle, tapering to a point at the tip
        pl = length * 0.24 * np.sin(np.pi * np.clip((t - 0.06) / 0.98, 0, 1)) ** 0.8 * (1 - 0.45 * t)
        if pl < 6: continue
        for side in (-1, 1):
            shade = r_.uniform(0.8, 1.15) * (1.08 if side < 0 else 0.9)
            pcol = col * shade
            # pinna midrib as a gently curved line angled toward the tip
            qa = base_a + side * np.radians(72)
            m = 14
            q = [pts[i].copy()]
            for k in range(m):
                qa_k = qa - side * np.radians(30) * (k / m)     # sweeps forward
                q.append(q[-1] + np.array([np.cos(qa_k), np.sin(qa_k)]) * pl / m)
            q = np.array(q)
            cv2.polylines(img, [q.astype(np.int32)], False, tuple(map(float, pcol * 0.7)), max(1, int(pl / 60)), cv2.LINE_AA)
            # pinnules: small rounded lobes on both sides of the pinna, shrinking outward
            npn = max(3, int(pl / 11))
            for k in range(npn):
                u = (k + 0.5) / npn
                idx = min(m - 1, int(u * m))
                c0 = q[idx] + (q[idx + 1] - q[idx]) * (u * m - idx)
                dd = q[idx + 1] - q[idx]; pa = np.arctan2(dd[1], dd[0])
                sz = pl * 0.12 * (1 - 0.7 * u) + 2.0
                for s2 in (-1, 1):
                    la = pa + s2 * np.radians(50)
                    cc = c0 + np.array([np.cos(la), np.sin(la)]) * sz * 0.55
                    cv2.ellipse(img, (int(cc[0]), int(cc[1])), (max(2, int(sz * 0.55)), max(1, int(sz * 0.30))),
                                np.degrees(la), 0, 360, tuple(map(float, pcol * (1.05 if s2 < 0 else 0.92))), -1, cv2.LINE_AA)
            # tiny tip lobe
            cv2.circle(img, (int(q[-1][0]), int(q[-1][1])), max(1, int(pl * 0.03)), tuple(map(float, pcol)), -1, cv2.LINE_AA)

def fiddlehead(img, x, y, h, col):
    """young fern unfurling: a stalk ending in a tight spiral"""
    stalk = np.array([[x, y], [x + 10, y - h * 0.5], [x + 30, y - h * 0.85]], np.float32)
    tt = np.linspace(0, 1, 40)[:, None]
    sp = (1 - tt) ** 2 * stalk[0] + 2 * (1 - tt) * tt * stalk[1] + tt ** 2 * stalk[2]
    cv2.polylines(img, [sp.astype(np.int32)], False, col, 8, cv2.LINE_AA)
    cx_, cy_ = stalk[2][0] + 20, stalk[2][1]
    th_ = np.linspace(np.pi, np.pi + 4.5 * np.pi, 120)
    rr_ = 34 * np.exp(-(th_ - np.pi) / 7)
    spiral = np.stack([cx_ + np.cos(th_) * rr_, cy_ + np.sin(th_) * rr_], 1)
    for i in range(len(spiral) - 1):
        cv2.line(img, tuple(spiral[i].astype(int)), tuple(spiral[i + 1].astype(int)), col, max(2, int(9 * (1 - i / 140))), cv2.LINE_AA)

for i in range(14):                                   # back layer, darker & in the mist
    x = rng.uniform(450, 2265); ln = rng.uniform(380, 560)
    ang = -np.pi / 2 + rng.normal(0, 0.55); curl = rng.choice([-1, 1]) * rng.uniform(0.8, 1.4)
    fern(img, x, 3300 + rng.uniform(0, 160), ln, ang, curl, (0.10, 0.22, 0.06), seed=300 + i)
for i, (x, y, ln, ang, curl) in enumerate([(700, 3470, 700, -1.0, 1.4), (900, 3470, 640, -1.45, 1.2), (1050, 3470, 600, -1.9, -1.1),
                                           (1350, 3470, 560, -1.3, 1.2), (2265, 3470, 680, -2.1, -1.3), (2100, 3470, 600, -1.75, -1.2),
                                           (1600, 3470, 500, -1.6, 1.0), (500, 3470, 560, -0.8, 1.3),
                                           (1200, 3470, 640, -1.75, -1.3), (1800, 3470, 620, -1.4, 1.3), (1950, 3470, 560, -2.3, -1.0),
                                           (800, 3470, 520, -2.1, -1.1), (1450, 3470, 660, -1.95, -1.2), (2200, 3470, 500, -1.2, 1.1)]):
    fern(img, x, y, ln, ang, curl, (0.16, 0.34, 0.08) if i % 2 else (0.22, 0.42, 0.10), seed=40 + i)

fiddlehead(img, 1180, 3470, 260, (0.30, 0.48, 0.12))
fiddlehead(img, 1880, 3470, 200, (0.26, 0.44, 0.10))

# tiny wildflowers among the moss
for _ in range(22):
    x, y = rng.uniform(800, 2250), rng.uniform(2700, 3150)
    if cv.mask[int(y), int(x)] < 0.5: continue
    col = [(0.95, 0.95, 1.0), (0.75, 0.65, 1.0), (1.0, 0.90, 0.45)][rng.integers(3)]
    for k in range(5):
        a = k * 2 * np.pi / 5
        cv2.circle(img, (int(x + np.cos(a) * 5), int(y + np.sin(a) * 5)), 4, col, -1, cv2.LINE_AA)
    cv2.circle(img, (int(x), int(y)), 3, (1.0, 0.85, 0.3), -1, cv2.LINE_AA)

# --- light + floating spores, atmosphere --------------------------------------------------
img = img + rays * (1 - 0.3 * v)
spores = cv.stars(np.zeros_like(img), n=900, color=(1.0, 1.0, 0.75), max_bright=0.9, where=shafts + 0.01)
img += spores + cv2.GaussianBlur(spores, (0, 0), 3) * 0.6
img = img + 0.15 * cv2.GaussianBlur(img, (0, 0), 25)
img = np.clip(img, 0, 1)
m = np.zeros((H, W), np.float32)
m[max(0, int(cy0) - 60):int(cy1) + 60, max(0, int(cx0) - 60):int(cx1) + 60] = 1
img *= (1 - 0.4 * cv2.GaussianBlur(m, (0, 0), 70))[..., None]
cv.save((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8), sys.argv[1] if len(sys.argv) > 1 else "art.png")
