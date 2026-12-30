"""Modalità gioco: ragnatele (tasto 2) e pallone (tasto 3)."""
import cv2
import numpy as np

MAX_WEBS = 5


def extended(pts, tip):
    return np.linalg.norm(pts[tip] - pts[0]) > 1.15 * np.linalg.norm(pts[tip - 2] - pts[0])


class Webs:
    """Chiudi la mano e riaprila di scatto per lanciare una ragnatela."""
    def __init__(self, sound):
        self.sound = sound
        self.webs, self.falling = [], []
        self.armed = []  # (polso, istante) dei pugni visti

    def clear(self):
        self.webs, self.falling, self.armed = [], [], []

    def update(self, hands, size, now, dt):
        w, h = size
        self.armed = [a for a in self.armed if now - a[1] < 0.8]
        for pts in hands:
            count = sum(extended(pts, t) for t in (8, 12, 16, 20))
            near = [a for a in self.armed if np.linalg.norm(a[0] - pts[0]) < 0.15 * w]
            if count == 0:
                self.armed = [a for a in self.armed if all(a is not n for n in near)]
                self.armed.append((pts[0], now))
            elif count >= 3 and near:
                self.armed = [a for a in self.armed if all(a is not n for n in near)]
                palm = (pts[0] + pts[9]) / 2
                target = np.clip(palm + (pts[9] - pts[0]) * 2.5, (60, 60), (w - 60, h - 60))
                self.webs.append(dict(start=palm, pos=target, born=now, speed=0.0,
                                      angle=np.random.uniform(0, np.pi),
                                      radius=np.random.uniform(0.09, 0.13) * w))
                self.sound("web")
                if len(self.webs) > MAX_WEBS:  # la più vecchia si stacca
                    self.falling.append(self.webs.pop(0))
        for web in self.falling:
            web["speed"] += 1500 * dt
            web["pos"] = web["pos"] + (0, web["speed"] * dt)
        self.falling = [f for f in self.falling if f["pos"][1] - f["radius"] < h]

    def draw(self, frame, now):
        white = (235, 235, 235)
        for web in self.webs + self.falling:
            grow = min(1.0, (now - web["born"]) / 0.2)
            center = web["start"] + (web["pos"] - web["start"]) * grow
            angles = web["angle"] + np.arange(10) * 2 * np.pi / 10
            spokes = np.stack([np.cos(angles), np.sin(angles)], axis=1) * web["radius"] * grow
            for spoke in spokes:
                cv2.line(frame, center.astype(int).tolist(),
                         (center + spoke).astype(int).tolist(), white, 1, cv2.LINE_AA)
            for k in (0.25, 0.45, 0.68, 0.92):
                cv2.polylines(frame, [(center + spokes * k).astype(np.int32)], True,
                              white, 1, cv2.LINE_AA)
            if grow < 1:  # filo mentre vola
                cv2.line(frame, web["start"].astype(int).tolist(),
                         center.astype(int).tolist(), white, 2, cv2.LINE_AA)


class Ball:
    """Indice e medio verso il basso fanno da gambe e calciano il pallone."""
    R = 40

    def __init__(self, sound):
        self.sound = sound
        self.clear()

    def clear(self):
        self.pos, self.vel = None, np.zeros(2)
        self.feet, self.prev, self.kicked = [], [], 0.0

    def update(self, hands, size, now, dt):
        w, h = size
        if self.pos is None:
            self.pos = np.array((w / 2, h / 2), dtype=float)
        dt = min(dt, 0.05)
        self.feet = []
        for pts in hands:
            legs = all(pts[t][1] > pts[t - 2][1] > pts[t - 3][1] for t in (8, 12))
            if legs and not extended(pts, 16) and not extended(pts, 20):
                self.feet += [(pts[0], pts[5], pts[8]), (pts[0], pts[9], pts[12])]
        for _, _, foot in self.feet:
            old = min(self.prev, key=lambda p: np.linalg.norm(p - foot), default=None)
            if old is None or now - self.kicked < 0.15:
                continue
            move = foot - old
            if np.linalg.norm(move) > 0.25 * w:
                continue
            # punto del percorso del piede più vicino al pallone
            t = np.clip((self.pos - old) @ move / (move @ move + 1e-6), 0, 1)
            away = self.pos - (old + move * t)
            dist = np.linalg.norm(away)
            if dist < self.R + 12:
                push = move / max(dt, 1e-3) * 0.9 + away / (dist + 1e-6) * 350
                self.vel = push - (0, 250)  # il calcio alza un po' la palla
                speed = np.linalg.norm(self.vel)
                self.vel *= min(1.0, 1800 / (speed + 1e-6))
                self.kicked = now
                self.sound("kick")
        self.prev = [f[2] for f in self.feet]

        self.vel[1] += 1400 * dt
        self.pos = self.pos + self.vel * dt
        for axis, limit in ((0, w), (1, h)):  # rimbalzo sui bordi
            if self.pos[axis] < self.R or self.pos[axis] > limit - self.R:
                self.pos[axis] = np.clip(self.pos[axis], self.R, limit - self.R)
                self.vel[axis] *= -0.7
                if axis == 1:
                    self.vel[0] *= 0.97

    def draw(self, frame, now):
        for hip, knee, foot in self.feet:
            line = np.array([hip, knee, foot]).astype(np.int32)
            cv2.polylines(frame, [line], False, (255, 120, 0), 10, cv2.LINE_AA)
            cv2.circle(frame, foot.astype(int).tolist(), 12, (30, 30, 30), -1, cv2.LINE_AA)
        if self.pos is None:
            return
        c = self.pos.astype(int).tolist()
        cv2.circle(frame, c, self.R, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(frame, c, self.R, (20, 20, 20), 2, cv2.LINE_AA)
        spin = self.pos[0] / self.R
        cv2.circle(frame, c, 11, (20, 20, 20), -1, cv2.LINE_AA)
        for a in spin + np.arange(5) * 2 * np.pi / 5:
            p = self.pos + np.array((np.cos(a), np.sin(a))) * self.R * 0.72
            cv2.circle(frame, p.astype(int).tolist(), 7, (20, 20, 20), -1, cv2.LINE_AA)
