"""WOW (진성): "막막하던 아이디어를 AI와 대화하다가 '이거다!' 싶었을 때"

Visual: down below, a dim fog of tangled scribbles — the stuck, going-in-circles
feeling. Out of it rise two voices: a warm amber ribbon (me) and a cool cyan ribbon
(AI), twisting around each other like a conversation, little sparks passing between
them on every turn. Where they finally meet, the idea clicks — a clean, radiant
geometric star bursts open in the dark.
"""
import os, sys
SKILL = os.environ.get("WOW_SKILL", "")
sys.path.insert(0, os.path.join(SKILL, "scripts"))
from wowlib import Canvas
import numpy as np, cv2

cv = Canvas(scale=0.5, seed=20261121 + 17)
rng = cv.rng
X, Y = cv.grid()
W, H = cv.W, cv.H
cx0, cy0, cx1, cy1 = cv.credits
A = np.array([1250.0, 3500.0]); B = np.array([1740.0, 1900.0])   # helix from fog to the idea
r, th = cv.polar(*B)

# --- background + low fog ----------------------------------------------------------------
hdr = cv.colorize(cv.fbm(4, 2), [(0, (0.004, 0.006, 0.014)), (1, (0.018, 0.022, 0.04))])
fog = cv.fbm(5, 3) * np.clip((Y - 2500) / 900, 0, 1)
hdr += fog[..., None] * np.array((0.06, 0.07, 0.09))

# --- tangled scribbles: going in circles -------------------------------------------------
scr = np.zeros_like(hdr)
for _ in range(70):
    x, y = rng.uniform(300, 2250), rng.uniform(2700, 3460)
    ang = rng.uniform(0, 2 * np.pi); turn = rng.normal(0, 0.15)
    pts = []
    for _ in range(rng.integers(120, 260)):
        turn = 0.92 * turn + rng.normal(0, 0.05)
        ang += turn + 0.06
        x += np.cos(ang) * 4; y += np.sin(ang) * 4
        pts.append((x, y))
    cv2.polylines(scr, [np.array(pts, np.int32)], False, (0.10, 0.11, 0.14), 2, cv2.LINE_AA)
hdr += scr * np.clip((Y - 2550) / 500, 0, 1)[..., None]

# --- the conversation: two ribbons twisting upward ---------------------------------------
t = np.linspace(0, 1, 2400)
d = B - A; L = np.linalg.norm(d); u = d / L; nrm = np.array([-u[1], u[0]])
center = A + np.outer(t, d)
amp = 230 * (1 - t) ** 0.9
glow = np.zeros_like(hdr)
ribbons = []
for phase, col in [(0.0, np.array((1.0, 0.62, 0.22))), (np.pi, np.array((0.25, 0.85, 1.0)))]:
    wave = np.sin(t * 2 * np.pi * 4.2 + phase)
    depth = np.cos(t * 2 * np.pi * 4.2 + phase)          # in front / behind
    pts = center + np.outer(amp * wave, nrm)
    ribbons.append((pts, depth))
    for i in range(len(t) - 1):
        if i % 2: continue
        b = (0.35 + 0.65 * (depth[i] * 0.5 + 0.5)) * (0.3 + 0.7 * t[i])
        w = max(2, int(3 + 9 * (depth[i] * 0.5 + 0.5) * (1 - 0.5 * t[i])))
        cv2.line(glow, tuple(pts[i].astype(int)), tuple(pts[i + 2 if i + 2 < len(t) else i + 1].astype(int)),
                 tuple(map(float, col * b * 0.55)), w, cv2.LINE_AA)
# sparks passing between the two voices (rungs)
(pa, da), (pb, db) = ribbons
for i in range(40, len(t) - 60, 55):
    p, q = pa[i], pb[i]
    k = rng.uniform(0.2, 0.8)
    m = p * (1 - k) + q * k
    cv2.line(glow, tuple(p.astype(int)), tuple(q.astype(int)), (0.10, 0.10, 0.12), 1, cv2.LINE_AA)
    c = np.array((1.0, 0.62, 0.22)) * (1 - k) + np.array((0.25, 0.85, 1.0)) * k
    cv2.circle(glow, tuple(m.astype(int)), int(4 + 6 * t[i]), tuple(map(float, c * 1.4)), -1, cv2.LINE_AA)
hdr += glow + cv2.GaussianBlur(glow, (0, 0), 6) * 1.0 + cv2.GaussianBlur(glow, (0, 0), 28) * 0.6

# --- the "이거다!" moment: radiant geometric star -------------------------------------------
hdr = cv.glow_blob(hdr, B[0], B[1], 520, (0.22, 0.17, 0.10), power=1.5)
hdr += np.exp(-(r / 70) ** 2)[..., None] * np.array((3.0, 2.8, 2.4))
geo = np.zeros_like(hdr)
for R, n, step, col in [(300, 12, 5, (1.0, 0.85, 0.55)), (190, 8, 3, (0.55, 0.90, 1.0)), (420, 24, 7, (0.6, 0.55, 0.45))]:
    ang0 = rng.uniform(0, np.pi)
    P = [(B[0] + R * np.cos(ang0 + 2 * np.pi * k / n), B[1] + R * np.sin(ang0 + 2 * np.pi * k / n)) for k in range(n)]
    for k in range(n):
        a, b = P[k], P[(k + step) % n]
        cv2.line(geo, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), tuple(c * 0.5 for c in col), 2, cv2.LINE_AA)
    for p in P:
        cv2.circle(geo, (int(p[0]), int(p[1])), 5, tuple(c * 1.5 for c in col), -1, cv2.LINE_AA)
    cv2.circle(geo, (int(B[0]), int(B[1])), R, tuple(c * 0.25 for c in col), 1, cv2.LINE_AA)
hdr += geo + cv2.GaussianBlur(geo, (0, 0), 5) * 0.8
rays = (0.5 + 0.5 * np.cos(th * 12)) ** 16 * np.exp(-r / 600) * (r > 60)
rays2 = (0.5 + 0.5 * np.cos(th * 12 + np.pi)) ** 30 * np.exp(-r / 300) * (r > 60)
hdr += (rays + 0.6 * rays2)[..., None] * np.array((1.0, 0.85, 0.6))
hdr = cv.stars(hdr, n=900, color=(1.0, 0.95, 0.85), max_bright=1.0, where=np.exp(-(r / 700) ** 2) + 0.01)

# --- tone map ------------------------------------------------------------------------------
hdr = hdr + 0.2 * cv2.GaussianBlur(hdr, (0, 0), 24)
img = 1 - np.exp(-hdr * 1.6)
m = np.zeros((H, W), np.float32)
m[max(0, int(cy0) - 60):int(cy1) + 60, max(0, int(cx0) - 60):int(cx1) + 60] = 1
img *= (1 - 0.45 * cv2.GaussianBlur(m, (0, 0), 70))[..., None]
cv.save((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8), sys.argv[1] if len(sys.argv) > 1 else "art.png")
