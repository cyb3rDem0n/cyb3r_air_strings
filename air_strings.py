"""Air Strings: crea corde virtuali con le mani e suonale davanti alla webcam."""
import argparse
import sys
import threading
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import sounddevice as sd

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")
MODEL_PATH = Path(__file__).with_name("hand_landmarker.task")

SR = 44100
# Pentatonica di Mi minore, dal grave all'acuto (Hz)
SCALE = [82.4, 98.0, 110.0, 123.5, 146.8, 164.8, 196.0, 220.0,
         246.9, 293.7, 329.6, 392.0, 440.0]
MAX_STRINGS = 6
PINCH_ON, PINCH_OFF = 0.30, 0.45  # isteresi, relativa alla dimensione della mano


def karplus_strong(freq, seconds=2.0, decay=0.996):
    """Sintesi di una corda pizzicata."""
    n = int(SR / freq)
    total = int(SR * seconds)
    out = np.zeros(total + n, dtype=np.float32)
    out[:n] = np.random.uniform(-1, 1, n)
    for start in range(n, total, n):  # un periodo alla volta
        prev = out[start - n:start]
        out[start:start + n] = decay * 0.5 * (prev + np.roll(prev, -1))
    out = out[:total]
    out *= np.linspace(1, 0, total, dtype=np.float32)
    return out


class Mixer:
    def __init__(self):
        self.notes = [karplus_strong(f) for f in SCALE]
        self.voices = []  # [indice_nota, posizione]
        self.lock = threading.Lock()

    def play(self, i):
        with self.lock:
            self.voices = self.voices[-11:] + [[i, 0]]

    def callback(self, outdata, frames, _time, _status):
        mix = np.zeros(frames, dtype=np.float32)
        with self.lock:
            for v in self.voices:
                chunk = self.notes[v[0]][v[1]:v[1] + frames]
                mix[:len(chunk)] += chunk
                v[1] += frames
            self.voices = [v for v in self.voices if v[1] < len(self.notes[v[0]])]
        outdata[:, 0] = np.clip(mix * 0.35, -1, 1)


def note_for_length(length, diagonal):
    """Corda corta = nota acuta."""
    t = np.clip((length / diagonal - 0.08) / 0.62, 0, 1)
    return int(round((1 - t) * (len(SCALE) - 1)))


def crosses(p, q, a, b):
    """True se il movimento p->q attraversa la corda a-b."""
    def side(o, u, v):
        return (u[0] - o[0]) * (v[1] - o[1]) - (u[1] - o[1]) * (v[0] - o[0])
    return side(a, b, p) * side(a, b, q) < 0 and side(p, q, a) * side(p, q, b) < 0


def is_fist(pts):
    wrist = pts[0]
    return all(np.linalg.norm(pts[tip] - wrist) < np.linalg.norm(pts[tip - 2] - wrist)
               for tip in (8, 12, 16, 20))


def pinch_ratio(pts):
    size = np.linalg.norm(pts[9] - pts[0]) + 1e-6
    return np.linalg.norm(pts[4] - pts[8]) / size


class Instrument:
    def __init__(self, mixer):
        self.mixer = mixer
        self.strings = []  # dict: a, b, note, hit
        self.preview = None
        self.tips = []  # posizioni degli indici nel frame precedente
        self.pinching = False
        self.fist_since = None
        self.ready_at = 0.0

    def clear(self):
        self.strings.clear()
        self.preview = None

    def update(self, hands, diagonal, now):
        fists = [is_fist(h) for h in hands]
        if any(fists):
            self.fist_since = self.fist_since or now
            if now - self.fist_since > 1.0:
                self.clear()
        else:
            self.fist_since = None

        limit = PINCH_OFF if self.pinching else PINCH_ON
        pinched = [(h[4] + h[8]) / 2 for h, f in zip(hands, fists)
                   if not f and pinch_ratio(h) < limit]
        if len(pinched) == 2:
            self.pinching = True
            self.preview = tuple(sorted(pinched, key=lambda p: p[0]))
            self.tips = []
            return
        if self.pinching:  # rilascio: la corda resta fissata
            self.pinching = False
            if self.preview is not None:
                a, b = self.preview
                length = np.linalg.norm(b - a)
                if length > 0.08 * diagonal:
                    new = dict(a=a, b=b, note=note_for_length(length, diagonal), hit=0.0)
                    self.strings = self.strings[-(MAX_STRINGS - 1):] + [new]
                    self.ready_at = now + 0.6  # evita pizzicate involontarie
            self.preview = None

        tips = [h[8] for h, f in zip(hands, fists) if not f]
        for tip in tips:
            if not self.tips or now < self.ready_at:
                break
            prev = min(self.tips, key=lambda p: np.linalg.norm(p - tip))
            if np.linalg.norm(prev - tip) > 0.35 * diagonal:
                continue  # salto: probabilmente è l'altra mano
            for s in self.strings:
                if now - s["hit"] > 0.12 and crosses(prev, tip, s["a"], s["b"]):
                    s["hit"] = now
                    self.mixer.play(s["note"])
        self.tips = tips

    def draw(self, frame, hands, now):
        for s in self.strings:
            a, b = s["a"], s["b"]
            age = now - s["hit"]
            t = np.linspace(0, 1, 40)[:, None]
            line = a + (b - a) * t
            color = (200, 220, 230)
            if age < 1.0:  # vibrazione
                d = (b - a) / (np.linalg.norm(b - a) + 1e-6)
                normal = np.array([-d[1], d[0]])
                line = line + normal * (np.sin(np.pi * t) * np.sin(age * 90) * 14 * (1 - age))
                color = (0, 200, 255)
            cv2.polylines(frame, [line.astype(np.int32)], False, color, 2, cv2.LINE_AA)
        if self.preview is not None:
            a, b = self.preview
            cv2.line(frame, a.astype(int).tolist(), b.astype(int).tolist(),
                     (0, 255, 0), 2, cv2.LINE_AA)
        for h in hands:
            cv2.circle(frame, h[8].astype(int).tolist(), 8, (255, 0, 255), -1)
        cv2.putText(frame, "Pizzica con 2 mani: crea | indice: suona | pugno 1s / C: cancella | Q: esci",
                    (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)


def ensure_model():
    if not MODEL_PATH.exists():
        print("Scarico il modello delle mani (solo al primo avvio)...")
        tmp = MODEL_PATH.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL, tmp)
        tmp.replace(MODEL_PATH)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0, help="indice della webcam")
    args = parser.parse_args()

    ensure_model()
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(args.camera, backend)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        sys.exit("Webcam non trovata: prova con --camera 1")

    vision = mp.tasks.vision
    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=MODEL_PATH.read_bytes()),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2)

    mixer = Mixer()
    instrument = Instrument(mixer)
    start = time.monotonic()
    last_ms = -1

    with vision.HandLandmarker.create_from_options(options) as detector, \
            sd.OutputStream(samplerate=SR, channels=1, dtype="float32",
                            latency="low", callback=mixer.callback):
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)  # effetto specchio
            h, w = frame.shape[:2]
            now = time.monotonic()
            last_ms = max(last_ms + 1, int((now - start) * 1000))
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = detector.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), last_ms)
            hands = [np.array([(p.x * w, p.y * h) for p in hand])
                     for hand in result.hand_landmarks]
            instrument.update(hands, float(np.hypot(w, h)), now)
            instrument.draw(frame, hands, now)
            cv2.imshow("Air Strings", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("c"):
                instrument.clear()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
