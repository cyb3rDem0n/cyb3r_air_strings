"""Tromba: pollice alla bocca, mignolo disteso, indice-medio-anulare come pistoni."""
import numpy as np

# pistoni premuti (indice, medio, anulare) -> (nome, Hz)
NOTES = {(0, 0, 0): ("Do", 261.6), (1, 0, 0): ("Re", 293.7), (0, 1, 0): ("Mi", 329.6),
         (0, 0, 1): ("Fa", 349.2), (1, 1, 0): ("Sol", 392.0), (0, 1, 1): ("La", 440.0),
         (1, 0, 1): ("Si", 493.9), (1, 1, 1): ("Do alto", 523.3)}


def extension(pts, tip):
    return np.linalg.norm(pts[tip] - pts[0]) / (np.linalg.norm(pts[tip - 2] - pts[0]) + 1e-6)


class Trumpet:
    def __init__(self):
        self.valves = [0, 0, 0]
        self.note = None
        self.candidate, self.since = None, 0.0
        self.mouth, self.face_w, self.seen = None, 0.0, -10.0
        self.held_at = -10.0

    def set_face(self, mouth, width, now):
        self.mouth, self.face_w, self.seen = mouth, width, now

    def update(self, hands, now):
        """Restituisce le mani che NON stanno suonando la tromba."""
        others, player = [], None
        near = self.mouth is not None and now - self.seen < 1.0  # la mano può coprire il viso
        for h in hands:
            limit = 0.75 if self.note else 0.55
            if (player is None and near and extension(h, 20) > 1.15
                    and np.linalg.norm(h[4] - self.mouth) < limit * self.face_w):
                player = h
            else:
                others.append(h)
        if player is None:
            if now - self.held_at > 0.15:
                self.note = self.candidate = None
            return others
        self.held_at = now
        for i, tip in enumerate((8, 12, 16)):
            r = extension(player, tip)
            if r < 1.08:
                self.valves[i] = 1
            elif r > 1.2:
                self.valves[i] = 0
        combo = tuple(self.valves)
        if combo != self.candidate:
            self.candidate, self.since = combo, now
        elif now - self.since >= 0.07:  # evita note di passaggio
            self.note = combo
        return others

    @property
    def freq(self):
        return NOTES[self.note][1] if self.note else 0.0

    @property
    def label(self):
        return "Tromba: " + NOTES[self.note][0] if self.note else ""
