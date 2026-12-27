"""The animals of the mountain (scenes.py). The sheep: round, curly wool, a face that looks around, and legs that stay where they step. They walk, turn, look for
grass under the snow, chew, blink, and now and then one lies down and dreams. A lamb follows its mother and hops.
Nothing changes from one picture to the next at once: a turn is a real turn.  plan(t) = the story in numbers, show(...) = into the picture."""
import functools, math

import numpy as np
from PIL import Image, ImageDraw

from lakeview import CREAM, F, GH, GW, N, PAD, W, H, rgb

BIG = 1.5                                            # drawn larger, so that the signs are finer than those of the land
YAWS = 8                                             # steps of the head from the front to one side
MILK, SHADE, NIGHT, PINK = rgb("fbf1c7"), rgb("a89f9a"), rgb("1d1715"), rgb("d3869b")
COATS = {"white": (MILK, rgb("a9a3a6")), "brown": (rgb("b08a68"), rgb("6a4c40"))}            # wool in the light and in the shadow
FACES = {"dark": (rgb("6e5a50"), rgb("9a8474")), "light": (rgb("d9c3a0"), rgb("f2e2bd"))}      # face, and around the mouth
# who: coat, face, home, foot, size, points a second
HERD = [("brown", "dark", 0.385, 263, 0.60, 8.0), ("white", "dark", 0.60, 284, 0.80, 11.0), ("white", "light", 0.795, 312, 0.94, 12.0), ("white", "dark", 0.235, 350, 1.16, 14.0)]
MOTHER = 3
ease = lambda q: (lambda v: v * v * (3 - 2 * v))(max(0.0, min(1.0, q)))


class Flock:
    def __init__(self, place, chance):
        """place = the mountain: its signs, its picture and its light. chance(...) = a number from 0 to 1, always the same for the same key."""
        self.place, self.chance, self.kept = place, functools.lru_cache(4000)(chance), {}

    # ------------------------------------------------------------ how they are drawn
    def sheet(self, w, h):
        h, w = math.ceil(h * BIG / GH) * GH, math.ceil(w * BIG / GW) * GW
        return np.zeros((h, w, 3), F), np.zeros((h, w, 1), F)

    @staticmethod
    def shape(layer, draw):
        """How much of each point is covered. draw(pen, p, k): p = points, k = how large one point is."""
        h, w = layer[1].shape[:2]
        im = Image.new("L", (w * 3, h * 3))
        draw(ImageDraw.Draw(im), lambda *q: [(x * BIG * 3, y * BIG * 3) for x, y in q], BIG * 3)
        return np.asarray(im.resize((w, h), Image.BOX), F)[..., None] / 255

    def ink(self, layer, draw, tone, much=1.0):
        m = self.shape(layer, draw) * F(much)
        px, a = layer
        px[:] = px * (1 - m) + tone * m
        a[:] = a + (1 - a) * m

    @staticmethod
    def oval(x, y, a, b, turn=0.0):
        c, s = math.cos(turn), math.sin(turn)
        ring = [(x + a * math.cos(q) * c - b * math.sin(q) * s, y + a * math.cos(q) * s + b * math.sin(q) * c) for q in np.linspace(0, 6.283, 40)]
        return lambda d, p, k: d.polygon(p(*ring), fill=255)

    def curls(self, layer, signs, tone, much, seed):
        """Rows of signs, every second one moved by half a sign, only where there is wool."""
        px, a = layer
        h, w = a.shape[:2]
        r, field = np.random.default_rng(seed), np.zeros((h + GH, w + 2 * GW), F)
        for j, y in enumerate(range(0, h - GH + 1, GH - 3)):
            for x in range(j % 2 * 4, w, GW + 1):
                dy = int(r.integers(0, 3))
                part = field[y + dy:y + dy + GH, x:x + GW]
                part[:] = np.maximum(part, self.place.ink[N[signs[r.integers(len(signs))]]][:part.shape[0]])
        m = field[:h, :w, None] * np.clip(a * 6 - 5, 0, 1) * F(much)
        px[:] = px * (1 - m) + tone * m

    def wool(self, w, h, puffs, coat, seed, signs="oO@oc6O"):
        """A cloud of wool: every puff has its own light from above, the whole one too."""
        s = self.sheet(w, h)
        high, low = COATS[coat]
        v, u = np.mgrid[0:s[1].shape[0], 0:s[1].shape[1]].astype(F) / F(BIG)
        y0, y1 = min(p[1] - p[2] for p in puffs), max(p[1] + p[2] for p in puffs)
        for x, y, r in puffs:
            m = self.shape(s, self.oval(x, y, r, r))
            q = np.clip(0.5 - (v - y) / r * 0.42 - (u - x) / r * 0.10, 0, 1) * 0.42 + np.clip(1 - (v - y0) / (y1 - y0), 0, 1) * 0.72 - 0.05
            tone = low * F(0.62) + (high * F(0.86) - low * F(0.62)) * np.clip(q, 0, 1)[..., None]
            s[0][:] = s[0] * (1 - m) + tone * m
            s[1][:] = s[1] + (1 - s[1]) * m
        light = np.clip(1.12 - 0.62 * (v - y0) / (y1 - y0), 0, 1)[..., None]
        self.curls(s, signs, low + (high * F(1.04) - low) * light, 0.80, seed)
        return self.done(s)

    @staticmethod
    def done(layer):
        """Smaller again: colour times how solid it is, and how solid it is; without the empty border."""
        px = np.dstack((layer[0] * layer[1], layer[1] * 255))
        h, w = px.shape[:2]
        im = Image.fromarray(np.clip(px, 0, 255).astype(np.uint8), "RGBX").resize((round(w / BIG), round(h / BIG)), Image.LANCZOS)
        ys, xs = np.nonzero(np.asarray(im)[..., 3] > 2)
        x0, y0 = max(0, xs.min() - 2), max(0, ys.min() - 2)
        return im.crop((x0, y0, xs.max() + 3, ys.max() + 3)), int(x0), int(y0)

    def body(self, coat):
        """The same from both sides, so a turn needs no other drawing. Its middle is at (44, 32)."""
        ring = [(44 + 27 * math.cos(q), 32 + 15 * math.sin(q), 9.2 + 1.3 * math.sin(3 * q + 1)) for q in np.linspace(0, 2 * math.pi, 14)[:-1]]
        ring = sorted(ring, key=lambda p: p[1])
        return self.wool(88, 64, [*ring[:6], (44, 32, 18), (28, 32, 15), (60, 32, 15), *ring[6:]], coat, 5)

    def ruff(self, coat):
        """The wool of the neck, and with other sizes the tail. Middle (16, 16)."""
        return self.wool(32, 32, [(16, 9, 7), (9, 14, 7), (23, 14, 7), (16, 16, 9), (11, 21, 7), (21, 21, 7)], coat, 8, "oOc")

    def leg(self, face):
        """Hip at (6, 3), the ground at y = 27."""
        s, tone = self.sheet(12, 30), FACES[face][0]
        self.ink(s, lambda d, p, k: d.polygon(p((3, 2), (9, 2), (8, 15), (8.3, 25), (3.7, 25), (4, 15)), fill=255), tone * 0.80)
        self.ink(s, lambda d, p, k: d.polygon(p((3, 2), (5.4, 2), (5.2, 25), (3.7, 25), (4, 15)), fill=255), tone * 1.12, 0.8)
        self.ink(s, lambda d, p, k: d.polygon(p((3.7, 22.5), (8.3, 22.5), (9, 27), (3, 27)), fill=255), NIGHT * 1.5)
        return self.done(s)

    def stand(self, face, side):
        """The four legs of a sheep that stands still, in one drawing: hips at y = 10, the snow at y = 34, the middle at x = 40."""
        px, a = np.zeros((40, 80, 3), F), np.zeros((40, 80, 1), F)
        im, x0, y0 = self.get("leg", face)
        leg = np.asarray(im)[..., :4].astype(F)
        for fx, far in ((-17, 1), (15, 1), (-14, 0), (18, 0)):
            x, y = 40 + fx * side - 6 + x0, 7 + y0 - 4 * far
            here = slice(y, y + leg.shape[0]), slice(x, x + leg.shape[1])
            m = leg[..., 3:] / 255
            px[here], a[here] = px[here] * (1 - m) + leg[..., :3] * F(0.72 if far else 0.98), a[here] + (1 - a[here]) * m
        return Image.fromarray(np.clip(np.dstack((px, a * 255)), 0, 255).astype(np.uint8), "RGBX"), 0, 0

    def head(self, coat, face, yaw, lid, ear):
        """yaw: -1 looks to the left, 0 at you, 1 to the right. lid: 1 = the eyes are open. ear: how far one ear hangs. The middle is at (30, 26)."""
        s, (tone, mouth), (high, low) = self.sheet(60, 58), FACES[face], COATS[coat]
        x, y, L = 30, 26, yaw * 7.5
        line = lambda *q, w=1.0: lambda d, p, k: d.line(p(*q), fill=255, width=max(1, round(w * k)), joint="curve")
        for side in (-1, 1):                             # ears: the one behind the head is shorter
            near = 1 - 0.42 * max(0.0, side * yaw)
            drop = 0.32 + (0.55 * ear if side * yaw <= 0 else 0.0)
            cx, cy = x + side * (12.5 * near + 2) - L * 0.25, y - 4 + 5 * drop
            self.ink(s, self.oval(cx, cy, 8.6 * near, 4.0, side * drop), tone * 0.82)
            self.ink(s, self.oval(cx + side * 0.6, cy + 0.6, 5.6 * near, 2.0, side * drop), PINK * 0.72 + tone * 0.15, 0.9)
        v = np.mgrid[0:s[1].shape[0], 0:s[1].shape[1]][0].astype(F)[..., None] / F(BIG)
        skull = tone * np.clip(1.14 - (v - 14) / 60, 0.6, 1.2)
        self.ink(s, self.oval(x + L * 0.15, y - 1, 11.2, 11.5), skull)
        self.ink(s, self.oval(x + L * 0.62, y + 7, 8.0 + abs(yaw), 9.4, -yaw * -0.42), skull)
        self.ink(s, self.oval(x + L * 0.98, y + 11.6, 6.7, 5.0, yaw * 0.2), mouth * 0.96)
        nx, ny = x + L * 1.12, y + 9.4
        self.ink(s, lambda d, p, k: d.polygon(p((nx - 2.7, ny - 1.2), (nx + 2.7, ny - 1.2), (nx, ny + 1.9)), fill=255), NIGHT * 1.6)
        self.ink(s, line((nx, ny + 1), (nx, ny + 4.0), (nx - 1.7, ny + 4.9), (nx - 3.6 + yaw, ny + 3.4), w=0.8), NIGHT, 0.8)
        self.ink(s, line((nx, ny + 4.0), (nx + 1.7, ny + 4.9), (nx + 3.6 + yaw, ny + 3.4), w=0.8), NIGHT, 0.8)
        for side in (-1, 1):                             # eyes: the far one goes around the head
            cx, cy = x + side * (6.7 - 1.5 * abs(yaw)) + L * 0.62, y + 0.6
            wide = 1 - 0.50 * max(0.0, side * yaw)
            if lid < 0.2:
                self.ink(s, line((cx - 2.8 * wide, cy), (cx, cy + 1.4), (cx + 2.8 * wide, cy), w=1.1), NIGHT, 0.95)
                continue
            self.ink(s, self.oval(cx, cy, 3.5 * wide, 3.7 * lid), rgb("fff6d8"))
            self.ink(s, self.oval(cx + yaw * 0.8, cy + 0.2, 2.5 * wide, 3.0 * lid), NIGHT)
            self.ink(s, self.oval(cx + yaw * 0.8 - 0.8 * wide, cy - 1.1 * lid, 0.95 * wide, 1.0 * lid), rgb("fffdf0"))
        tuft = [(-7.5, -8.5, 4.6), (7.5, -8.5, 4.6), (-3.6, -11.8, 5.2), (3.8, -11.8, 5.2), (0, -8.4, 5.4)]
        for i, (dx, dy, r) in enumerate(tuft):           # a cap of wool
            q = np.clip(0.95 - (v - (y + dy - r)) / (2 * r) * 0.5, 0, 1)
            self.ink(s, self.oval(x + dx + L * 0.10, y + dy, r, r * 0.92), low * 0.75 + (high * 0.95 - low * 0.75) * q)
        for dx, dy in ((-4, -10), (4, -10.4), (0, -7)):
            self.ink(s, lambda d, p, k: d.arc([*p((x + dx - 2.2 + L * 0.1, y + dy - 2.2))[0], *p((x + dx + 2.2 + L * 0.1, y + dy + 2.2))[0]], 20, 300, fill=255, width=round(0.8 * k)), low * 0.72, 0.75)
        return self.done(s)

    def shadow(self):
        v, u = np.mgrid[-1:1:14j, -1:1:80j].astype(F)
        a = np.clip(1 - np.hypot(u, v), 0, 1)[..., None] ** 0.8 * F(0.60 * 255)
        return Image.fromarray(np.dstack((a * 0.06, a * 0.07, a * 0.13, a)).astype(np.uint8), "RGBX"), 0, 0

    # ------------------------------------------------------------ every drawing once
    def names(self):
        yield ("shadow",)
        looks = dict.fromkeys((coat, face) for coat, face, *_ in HERD)
        for coat in dict.fromkeys(c for c, _ in looks):
            yield from (("body", coat), ("ruff", coat))
        for face in dict.fromkeys(f for _, f in looks):
            yield from (("leg", face), ("stand", face, -1), ("stand", face, 1))
        for look in looks:
            yield from (("head", *look, k, 3, 0) for k in range(-YAWS, YAWS + 1))
            yield from (("head", *look, k, lid, 0) for k in range(-YAWS, YAWS + 1) for lid in range(3))
            yield from (("head", *look, k, 3, e) for k in (-YAWS, YAWS) for e in (1, 2, 3))

    def get(self, *name):
        if name not in self.kept:
            kind, *q = name
            self.kept[name] = self.head(q[0], q[1], q[2] / YAWS, q[3] / 3, q[4] / 3) if kind == "head" else getattr(self, kind)(*q)
        return self.kept[name]

    # ------------------------------------------------------------ the story
    def spot(self, n, k):
        return HERD[n][2] * W + 60 * (2 * self.chance(n, k, "x") - 1)

    def one(self, n, t):
        """One sheep: where it is, where it looks and what it does. It turns, walks, rests, and at the end of a lap it stands again."""
        fast, chance = HERD[n][5], self.chance
        long = 19 + 8 * chance(n, "long")
        k, f = divmod(t / long + chance(n, "start"), 1)
        s, k = f * long, int(k)
        a, b, c = (self.spot(n, k + j) for j in (-1, 0, 1))
        old, new = (-1.0 if b < a else 1.0), (-1.0 if c < b else 1.0)
        turn = ease((s - 0.2) / 1.5)
        begin = 1.1 if old != new else 0.2
        soft, whole = 0.8, abs(c - b) / fast               # the first and the last step are slower
        soft = min(soft, whole)
        q = max(0.0, min(whole + soft, s - begin))
        way = q * q / (2 * soft) if q < soft else q - soft / 2 if q < whole else whole - (whole + soft - q) ** 2 / (2 * soft)
        speed = min(1.0, q / soft, (whole + soft - q) / soft)
        rest = begin + whole + soft
        gap = long - rest                                  # what it does when it is there
        ramp = lambda a_, b_, soft_: ease(min((s - a_) / soft_, (b_ - s) / soft_))
        p = dict(x=b + new * fast * way, side=old + (new - old) * turn, step=max(0.0, speed), graze=0.0, look=0.0, lie=0.0, lid=1.0, ear=0.0,
                 breath=math.sin(t * 1.7 + n * 2), turning=math.sin(math.pi * turn) if old != new else 0.0)
        what = chance(n, k, "what")
        if gap > 9 and what < 0.18:                        # lies down and dreams
            p["lie"] = ramp(rest + 0.3, long - 0.1, 2.6)
            p["lid"] = 1 - ramp(rest + 3.0, long - 2.5, 0.6)
        elif gap > 3 and what < 0.40:                      # looks at you
            p["look"] = ramp(rest + 0.3, long - 0.3, 0.8)
        elif gap > 2.4:                                    # grass under the snow; sometimes it looks up in between and chews
            p["graze"] = ramp(rest + 0.1, long - 0.1, 1.0)
            if gap > 7:
                m = rest + gap * (0.42 + 0.2 * chance(n, k, "up"))
                p["graze"] *= 1 - ramp(m - 1.5, m + 1.5, 0.8)
        for i in range(6):                                 # blinks and ears
            at = long * (i + 0.8 * chance(n, k, i, "blink")) / 6
            p["lid"] = min(p["lid"], 1 - ramp(at, at + 0.40, 0.13))
            if i % 2:
                at += 1.3
                p["ear"] = max(p["ear"], ramp(at, at + 0.5, 0.2) * (1 - p["look"]))
        return p

    def lamb(self, t):
        """It follows its mother, a little late, and hops now and then."""
        late = lambda v: self.one(MOTHER, v - 1.5)
        m, before, after = late(t), late(t - 0.05), late(t + 0.05)
        x = lambda q: q["x"] + 90 + 9 * math.sin(q["x"] * 0.06)           # it stands when she stands
        p = {**m, "x": x(m), "breath": math.sin(t * 2.3)}
        p["step"] = min(1.0, abs(x(after) - x(before)) / 0.1 / 9)
        k, s = divmod(t, 9.0)
        jump = 0.0
        if self.chance(k, "hop") < 0.5:
            a = 1 + 4 * self.chance(k, "when")
            u = (s - a) / 0.55
            if 0 < u < 3:
                jump = math.sin(math.pi * (u % 1)) * (1, 0.8, 0.5)[int(u)]
        p["graze"] *= 1 - ease(jump * 3)
        p["graze"] = p["graze"] * ease(1.4 * math.sin(t * 0.21) + 0.9)
        p["jump"] = jump
        return p

    def plan(self, t):
        """All numbers of the herd that are seen; head = where it looks, from side and look."""
        out = {}
        for n, p in [*((n, self.one(n, t)) for n in range(len(HERD))), ("_lamb", self.lamb(t))]:
            p["head"] = p["side"] * (1 - 0.95 * p.pop("look"))
            out.update((f"{key}{n}", float(v)) for key, v in p.items())
        return out

    # ------------------------------------------------------------ into the picture
    def lay(self, name, x, y, mx, my, light, wide=1.0, tall=1.0, angle=0.0):
        """A drawing with its point (mx, my) at (x, y), also between two points."""
        im, x0, y0 = self.get(*name)
        x, y, mx, my, (w, h) = x + PAD, y + PAD, mx - x0, my - y0, im.size
        c, s = math.cos(angle), math.sin(angle)
        corner = [(x + (u - mx) * wide * c - (v - my) * tall * s, y + (u - mx) * wide * s + (v - my) * tall * c) for u in (0, w) for v in (0, h)]
        pic = self.place.canvas
        x0, y0 = max(0, math.floor(min(q[0] for q in corner)) - 1), max(0, math.floor(min(q[1] for q in corner)) - 1)
        x1, y1 = min(pic.shape[1], math.ceil(max(q[0] for q in corner)) + 1), min(pic.shape[0], math.ceil(max(q[1] for q in corner)) + 1)
        if x1 <= x0 or y1 <= y0:
            return
        dx, dy = x0 - x, y0 - y
        px = np.asarray(im.transform((x1 - x0, y1 - y0), Image.AFFINE, (c / wide, s / wide, (dx * c + dy * s) / wide + mx, -s / tall, c / tall, (-dx * s + dy * c) / tall + my), Image.BILINEAR)).astype(F)
        part = pic[y0:y1, x0:x1]
        part[:] = np.minimum(px[..., :3] * light + part * (1 - px[..., 3:] * F(1 / 255)), 255)

    def show(self, t, p, coat, face, foot, size, light, baby=False):
        """All parts of one sheep. side goes from -1 (left) to 1 (right); in between it is seen from the front."""
        x, side, lie, graze, look = p["x"], p["side"], p["lie"], p["graze"], p["look"]
        big = size * (0.60 if baby else 1.0)                # a lamb: small body, large head, long legs
        long, top = 1 - abs(side), p.get("jump", 0.0) * 13 * size
        tall = 24 * big * (1.12 if baby else 1.0)
        wide = 1 - 0.30 * long
        hip = foot - top - tall * (1 - 0.64 * lie) - 11 * big                              # the middle of the body
        hip += 0.5 * big * math.sin(4 * math.pi * x / (26 * big)) * p["step"]
        self.lay(("shadow",), x, foot - 1, 40, 7, 1.0, 0.98 * big * wide * (1 - top / 60), 0.85 * big)
        stride = 13 * big                                  # the feet stand on the snow while the body goes on
        def legs(behind):
            for i, (fx, far) in enumerate(((-17, 1), (15, 1), (-14, 0), (18, 0))):
                if far != behind or lie > 0.9:
                    continue
                u = (x * (1 if side > 0 else -1) / (2 * stride) + (0.0, 0.5, 0.5, 0.0)[i]) % 1
                go = stride * (0.5 - 2 * u if u < 0.5 else -0.5 + 2 * (u - 0.5)) * p["step"] * side
                up = (math.sin(math.pi * (u - 0.5) * 2) * 3.4 * big * p["step"] if u >= 0.5 else 0.0) + abs(math.sin(math.pi * p["turning"] * 1.0 + i * 1.6)) * 2.2 * big * p["turning"]
                hx = x + (fx * side + (9 if far else -9) * long) * big
                down = foot - top - up - (3.5 * big if far else 0) + top * 0.25 * (i % 2)
                hy = hip + 6 * big
                far_ = math.hypot(go, down - hy)
                self.lay(("leg", face), hx, hy, 6, 3, light * F(0.72 if far else 0.98), big, max(0.05, far_ / 24), -math.atan2(go, down - hy))
        still = p["step"] < 1e-4 and p["turning"] < 1e-4 and top == 0 and abs(side) > 0.9999 and lie < 0.9
        if still:                                          # hips and feet are where legs() would put them
            hy = hip + 6 * big
            self.lay(("stand", face, round(side)), x, foot, 40, 34, light, big, (foot - hy) / (24 * big) * big)
        else:
            legs(1)
        self.lay(("ruff", coat), x - 33 * side * big, hip - 3 * big + 0.8 * big * math.sin(t * 5.1 + foot) * (p["ear"] + 0.15), 16, 16, light * F(0.92), 0.55 * big, 0.62 * big, 0.3 * side)       # tail
        if not still:
            legs(0)
        puff = 1 + 0.014 * p["breath"]
        self.lay(("body", coat), x, hip, 44, 32, light, big * wide, big * puff)
        # head: up, down in the snow, or towards you
        nod = 1.3 * math.sin(4 * math.pi * x / (26 * big) + 1) * p["step"]
        chew = math.sin(t * 8.5) * ease(graze * 3 - 2)
        hb = size * (0.72 if baby else 0.94)
        hx = x + (30 * side * (1 - 0.10 * look) + 5 * side * graze) * big
        hy = hip + (-15 + 26 * graze + 5 * lie * (1 - p["lid"]) + 0.4 * p["breath"]) * big + (nod + 0.9 * chew) * size
        if graze > 0:
            hy = min(hy, hy * (1 - graze) + (foot - top - 13 * hb + 0.9 * chew * size) * graze) if baby else hy + 1.5 * graze * size
        self.lay(("ruff", coat), x + (24 * side + 2 * side * graze) * big, hip * 0.5 + hy * 0.5 + 2 * big, 16, 16, light * F(0.97), 0.92 * big, 0.98 * big)
        yaw = round(side * (1 - 0.95 * look) * YAWS)
        lid, ear = round(p["lid"] * 3), round(p["ear"] * 3)
        self.lay(("head", coat, face, yaw, lid, ear if lid == 3 and abs(yaw) == YAWS else 0), hx, hy, 30, 26, light, hb, hb, side * (0.42 * graze + 0.10 * lie * (1 - p["lid"])))
        return hx + 9 * side * hb, hy + 12 * hb

    def steps(self, t, n):
        """Footprints: from the walks of this lap and the last one, and the snow fills them again."""
        foot, size, fast, long = *HERD[n][3:], 19 + 8 * self.chance(n, "long")
        k, f = divmod(t / long + self.chance(n, "start"), 1)
        xs, ages = [], []
        for j in (0, 1):
            b, c = self.spot(n, int(k) - j), self.spot(n, int(k) - j + 1)
            way = np.arange(6 * size, abs(c - b), 13 * size)
            xs.append(b + math.copysign(1, c - b) * way)
            ages.append((f + j) * long - 1.5 - way / fast)
        x, age = np.concatenate(xs), np.concatenate(ages)
        a = np.clip(age / 1.5, 0, 1) * np.clip(1 - age / 30, 0, 1) * 0.62
        return x, foot - 2 + 3 * size * (np.arange(len(x)) % 2 * 2 - 1), np.full(len(x), N["o"] if size > 0.9 else N[","]), a

    def air(self, t, n, x, y, p, foot, size, light):
        """Breath in the cold, crumbs of snow while it eats, and dreams."""
        side = 1 if p["side"] > 0 else -1
        put = self.place.put
        if p["graze"] < 0.3 and p["lid"] > 0.5:
            u = (t / 3.7 + n * 0.37) % 1 * 2.2
            if u < 1:
                i = np.arange(3)
                put(x + side * (4 + (15 + 5 * i) * u), y - 3 - i * 3 * u - 5 * u * u, np.array([N[c] for c in "~o."]), 0.55 * math.sin(math.pi * u) ** 0.8 * (1 - 0.22 * i), CREAM * light)
        if p["graze"] > 0.9:
            i = np.arange(3)
            u = (t * 1.35 + i / 3) % 1
            put(x + side * (2 + (i - 1) * 9 * u), foot - 2 - 11 * np.sin(math.pi * u) * size, np.array([N[c] for c in ".'*"]), 0.8 * (1 - u) * (p["graze"] - 0.9) * 10, CREAM * light)
        if p["lie"] > 0.9 and p["lid"] < 0.5:
            i = np.arange(3)
            u = (t * 0.24 + i / 3) % 1
            put(x + side * (8 + 16 * u + 3 * np.sin(u * 7 + i)), y - 22 - 36 * u, np.array([N[c] for c in "zzZ"])[np.minimum(2, (u * 3).astype(int))], 0.85 * np.sin(math.pi * u) * (1 - 2 * p["lid"]), rgb("d5c4a1") * light)

    def cast(self, t, light):
        """What scenes.py puts into the picture: (foot, draw) for each, so that whoever is in front is drawn last."""
        self.place.put(*(np.concatenate(v) for v in zip(*(self.steps(t, n) for n in range(len(HERD))))), rgb("5f7386") * light)
        def draw(n, p, coat, face, foot, size, baby=False):
            x, y = self.show(t, p, coat, face, foot, size, light, baby)
            self.air(t, n, x, y, p, foot, size * (0.6 if baby else 1), light)
        todo = [(foot, lambda n=n, a=(coat, face, foot, size): draw(n, self.one(n, t), *a)) for n, (coat, face, _, foot, size, _) in enumerate(HERD)]
        coat, face, _, foot, size, _ = HERD[MOTHER]
        return todo + [(foot + 8, lambda: draw(7, self.lamb(t), coat, face, foot + 8, size, True))]


# ---------------------------------------------------------------- the others, who only pass by
def curve(points, n=9):
    """A soft closed line through the points."""
    p, out = np.array(points, float), []
    for i in range(len(p)):
        a, b, c, d = p[i - 1], p[i], p[(i + 1) % len(p)], p[(i + 2) % len(p)]
        out += [tuple(0.5 * (2 * b + (c - a) * q + (2 * a - 5 * b + 4 * c - d) * q * q + (3 * b - a - 3 * c + d) * q ** 3)) for q in np.arange(n) / n]
    return out


# legs: how long, how wide, where (front, hind), colour, colour of the foot, length of a step.  how: walk, hop or waddle
BEASTS = {
    "fox": dict(legs=(17, 4.4, (30, 61), "a5522a", "3c2a24", 15), how="walk", wide=106, high=60, foot=52),
    "stag": dict(legs=(33, 4.6, (40, 77), "8a5e3c", "33241c", 24), how="walk", wide=100, high=112, foot=104),
    "bear": dict(legs=(19, 12, (36, 88), "5c4436", "2c211c", 20), how="walk", wide=118, high=78, foot=70),
    "hare": dict(how="hop", wide=58, high=52, foot=44),
    "penguin": dict(how="waddle", wide=40, high=56, foot=50)}


class Guests(Flock):
    """A fox, a stag, a bear, a hare and a penguin, drawn from the left side and mirrored for the other way."""
    def names(self):
        for kind, b in BEASTS.items():
            yield from (("beast", kind, left) for left in (0, 1))
            if "legs" in b:
                yield ("limb", kind)

    def fur(self, s, points, high, low, signs, seed, much=0.55):
        """A part of the body with light from above, its signs and a soft dark line around it."""
        points = curve(points)
        y0, y1 = min(p[1] for p in points), max(p[1] for p in points)
        v = np.mgrid[0:s[1].shape[0], 0:s[1].shape[1]][0].astype(F)[..., None] / F(BIG)
        tone = rgb(low) + (rgb(high) - rgb(low)) * np.clip(1.05 - (v - y0) / (y1 - y0) * 1.1, 0, 1)
        part = self.sheet(s[1].shape[1] / BIG - 0.01, s[1].shape[0] / BIG - 0.01)
        self.ink(part, lambda d, p, k: d.polygon(p(*points), fill=255), tone * F(0.86))
        if signs:
            self.curls(part, signs, tone * F(1.32) + 8, much, seed)
        a = part[1]
        s[0][:], s[1][:] = s[0] * (1 - a) + part[0] * a, s[1] + (1 - s[1]) * a

    def eye(self, s, x, y, r=1.9):
        self.ink(s, self.oval(x, y, r, r * 1.1), NIGHT)
        self.ink(s, self.oval(x - r * 0.35, y - r * 0.4, r * 0.38, r * 0.38), rgb("fffdf0"))

    def limb(self, kind):
        long, wide, _, tone, foot, _ = BEASTS[kind]["legs"]
        s = self.sheet(wide + 8, long + 8)
        x, w = wide / 2 + 4, wide / 2
        self.ink(s, lambda d, p, k: d.polygon(p((x - w * 1.25, 2), (x + w * 1.25, 2), (x + w * 0.75, long * 0.55), (x + w * 0.7, long + 1), (x - w * 0.8, long + 1), (x - w * 0.7, long * 0.55)), fill=255), rgb(tone) * 0.9)
        self.ink(s, lambda d, p, k: d.polygon(p((x - w * 0.75, long * 0.72), (x + w * 0.7, long * 0.72), (x + w * 0.8, long + 3), (x - w * 1.2, long + 3)), fill=255), rgb(foot))
        return self.done(s)

    def beast(self, kind, left):
        b = BEASTS[kind]
        s = self.sheet(b["wide"], b["high"])
        fur, eye = (lambda *a, **k: self.fur(s, *a, **k)), (lambda *a: self.eye(s, *a))
        dot = lambda x, y, a_, b_, tone, turn=0.0, much=1.0: self.ink(s, self.oval(x, y, a_, b_, turn), rgb(tone), much)
        line = lambda tone, w, *q: self.ink(s, lambda d, p, k: d.line(p(*q), fill=255, width=max(1, round(w * k)), joint="curve"), rgb(tone))
        if kind == "fox":
            fur([(62, 27), (72, 22), (86, 23), (98, 30), (103, 38), (94, 41), (80, 39), (66, 36)], "f28a2e", "b04f1c", "~-~", 3)
            fur([(92, 26), (99, 30), (104, 38), (95, 41), (91, 34)], "fbf1c7", "cbb894", "", 3)
            fur([(24, 25), (34, 22), (50, 23), (64, 23), (70, 30), (67, 39), (54, 41), (38, 41), (27, 40), (22, 33)], "f28a2e", "b04f1c", ";,;:", 4)
            fur([(22, 28), (30, 27), (33, 35), (27, 42), (21, 36)], "fbf1c7", "d0bd98", "", 4)
            for x in (17, 27):
                fur([(x - 4, 17), (x, 4), (x + 4.5, 16)], "e27a26", "8a3c18", "", 5)
                dot(x + 0.2, 13, 1.5, 3.6, "3c2a24")
            fur([(4, 25), (12, 16), (22, 13), (31, 17), (32, 26), (24, 31), (13, 30)], "f59433", "c65e20", "", 6)
            fur([(4, 25.5), (13, 24.5), (22, 28), (22, 31.5), (12, 30.5)], "fbf1c7", "dccba6", "", 6)
            dot(4.6, 24.8, 2.1, 1.8, "1d1715")
            eye(16, 21)
        elif kind == "stag":
            for back, tone in ((5, "a08a6c"), (0, "d5c4a1")):  # antlers
                x = 25 + back
                line(tone, 2.2, (x, 30), (x + 5, 21), (x + 5, 12), (x + 1, 3))
                line(tone, 1.8, (x + 2, 26), (x - 6, 20), (x - 8, 12))
                line(tone, 1.8, (x + 5, 17), (x + 12, 12), (x + 13, 4))
            fur([(84, 56), (91, 52), (94, 58), (90, 66)], "fbf1c7", "c8b590", "", 7)
            fur([(33, 57), (48, 53), (66, 54), (82, 53), (89, 62), (86, 76), (72, 79), (54, 80), (39, 80), (32, 70)], "bd8a58", "6e472e", ";:;,", 8)
            fur([(20, 34), (31, 31), (39, 42), (46, 55), (44, 70), (34, 72), (30, 58), (25, 44)], "b98453", "835638", ":;", 9)
            fur([(29, 58), (36, 62), (37, 74), (31, 70)], "e6d3ac", "b59a74", "", 9)
            fur([(31, 33), (42, 29), (44, 32), (34, 37)], "a87446", "7a5034", "", 9)
            fur([(9, 43), (17, 35), (27, 29), (35, 34), (32, 42), (22, 45), (13, 48)], "c08d5a", "8f6040", "", 10)
            dot(10.2, 44, 2.2, 2.0, "1d1715")
            dot(14, 46.8, 3.6, 1.4, "e6d3ac", -0.2, 0.8)
            eye(24, 36, 2.0)
        elif kind == "bear":
            fur([(26, 30), (42, 17), (62, 13), (84, 15), (101, 24), (108, 40), (104, 57), (84, 61), (56, 61), (34, 58), (24, 46)], "8d6a50", "49352b", "%&%#", 11, 0.42)
            for x in (20, 34):
                dot(x, 18, 5.2, 5.2, "6a4e3e")
                dot(x - 0.4, 18.6, 2.7, 2.7, "3c2c25")
            fur([(8, 37), (13, 25), (25, 17), (38, 20), (44, 34), (38, 47), (24, 49), (13, 46)], "94705a", "5c4437", "%;", 12, 0.32)
            fur([(5, 38), (12, 33), (21, 35), (22, 43), (14, 47), (7, 44)], "c4a383", "927258", "", 12)
            dot(7.4, 37.4, 3.0, 2.3, "1d1715")
            line("2c211c", 0.9, (9, 42), (14, 43.6), (18, 42))
            eye(19, 29.5, 1.9)
        elif kind == "hare":
            fur([(41, 27), (47, 25), (49, 31), (44, 34)], "fbf1c7", "cfc2a4", "", 13)
            for x, e in ((17, 0), (22, 3)):
                fur([(x - 2, 16), (x + 2 + e, 3), (x + 6 + e, 2), (x + 5, 17)], "d8cab0", "93846f", "", 14)
                line("d3869b", 1.2, (x + 1.4, 14), (x + 3.7 + e, 5.5))
            fur([(18, 25), (27, 20), (38, 21), (45, 29), (44, 40), (32, 42), (22, 40)], "dccfb6", "8f806d", ",;", 15)
            fur([(28, 41), (37, 38), (43, 41), (42, 44), (30, 44)], "d5c4a1", "9a8b76", "", 15)
            fur([(17, 36), (23, 36), (22, 44), (14, 44)], "d5c4a1", "9a8b76", "", 15)
            fur([(6, 22), (12, 15), (21, 14), (27, 20), (24, 28), (14, 29)], "e2d6be", "a89984", "", 16)
            dot(6.8, 21.6, 1.5, 1.2, "b8707c")
            eye(14.4, 20.4, 1.9)
        else:
            for x in (14, 23):
                dot(x, 48, 5, 2.2, "fe9a19")
            fur([(12, 22), (22, 17), (31, 24), (33, 38), (28, 48), (14, 48), (8, 40), (9, 29)], "6d7f8c", "2c363e", "", 17)
            fur([(11, 24), (17, 21), (22, 28), (22, 42), (16, 47), (10, 43), (8, 34)], "fffaea", "c9c4b4", "'.", 18)
            fur([(24, 25), (30, 27), (34, 40), (28, 41), (24, 34)], "56666f", "273036", "", 19)
            fur([(9, 13), (15, 5), (25, 6), (28, 15), (23, 23), (13, 22)], "6d7f8c", "33404a", "", 20)
            dot(14.6, 15.4, 5.0, 4.6, "fbf1c7")
            self.ink(s, lambda d, p, k: d.polygon(p((10.5, 13.6), (10.5, 18), (3, 16.4)), fill=255), rgb("fe9a19"))
            eye(14.6, 14)
        im, x0, y0 = self.done(s)
        if left:
            return im, x0, y0
        return im.transpose(Image.FLIP_LEFT_RIGHT), b["wide"] - x0 - im.size[0], y0

    def beside(self, t, kind, x, foot, left, gone, still, size, light):
        """One of them. gone = how far it has walked, still = 1 when it stands."""
        b, way = BEASTS[kind], -1 if left else 1
        wide, base, up, angle = b["wide"], b["foot"], 0.0, 0.0
        name = ("beast", kind, int(left))
        if b["how"] == "hop":
            u = gone / 40 % 1
            up, angle = 13 * math.sin(math.pi * u) * (1 - still), way * 0.30 * math.cos(math.pi * u) * -math.sin(math.pi * u) * 2 * (1 - still)
        elif b["how"] == "waddle":
            angle = 0.11 * math.sin(math.pi * gone / 9) * (1 - still)
            up = 1.6 * abs(math.sin(math.pi * gone / 9)) * (1 - still)
        self.lay(("shadow",), x, foot - 1, 40, 7, 1.0, size * wide / 86 * (1 - up / 50), 0.9 * size)
        breath = 1 + 0.008 * math.sin(t * 1.6)
        bob = 0.0
        if "legs" in b:
            long, _, at, _, _, stride = b["legs"]
            stride *= size
            bob = 0.8 * size * math.sin(2 * math.pi * gone / stride) * (1 - still)
            for far in (1, 0):
                for i, hx in enumerate(at):
                    u = (gone / (2 * stride) + (0.25 if i else 0.0) + 0.5 * far) % 1
                    go = stride * (0.5 - 2 * u if u < 0.5 else 2 * u - 1.5) * (1 - still)
                    lift = 4.5 * size * math.sin(math.pi * (2 * u - 1)) * (1 - still) if u >= 0.5 else 0.0
                    px = x - way * (hx - wide / 2 - 4 * far * (1 if i else -1)) * size
                    hip, down = foot - long * size, foot - lift - 2.5 * size * far
                    dx = go * way
                    self.lay(("limb", kind), px, hip, b["legs"][1] / 2 + 4, 3, light * F(0.70 if far else 1.0), size, math.hypot(dx, down - hip) / long, -math.atan2(dx, down - hip))
        self.lay(name, x, foot - up + bob, wide / 2, base, light, size, size * breath, angle)
