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

from games import Ball, Webs
from trumpet import Trumpet

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")
MODEL_PATH = Path(__file__).with_name("hand_landmarker.task")

SR = 44100
# Pentatonica di Mi minore, dal grave all'acuto (Hz)
SCALE = [82.4, 98.0, 110.0, 123.5, 146.8, 164.8, 196.0, 220.0,
         246.9, 293.7, 329.6, 392.0, 440.0]
FACE_URL = ("https://storage.googleapis.com/mediapipe-models/face_detector/"
            "blaze_face_short_range/float16/1/blaze_face_short_range.tflite")
FACE_PATH = Path(__file__).with_name("blaze_face.tflite")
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


DRUM_FREQS = [70, 110, 170]  # tamburo grande, medio, piccolo
DRUM = len(SCALE)             # indice del primo tamburo nel mixer
CYMBAL = DRUM + len(DRUM_FREQS)


def drum_sound(freq, seconds=0.6):
    """Seno con intonazione che cala + breve colpo di rumore sulla pelle."""
    t = np.arange(int(SR * seconds)) / SR
    phase = 2 * np.pi * np.cumsum(freq * (1 + np.exp(-t * 30))) / SR
    body = np.sin(phase) * np.exp(-t * 8)
    attack = np.random.uniform(-1, 1, len(t)) * np.exp(-t * 80) * 0.4
    return ((body + attack) * 1.6).astype(np.float32)


def cymbal_sound(decay, seconds=1.8):
    """Rumore filtrato (solo acuti) + parziali metalliche non armoniche."""
    t = np.arange(int(SR * seconds)) / SR
    noise = np.diff(np.random.uniform(-1, 1, len(t) + 1)) * 0.5
    metal = sum(np.sin(2 * np.pi * f * t) for f in (3140, 4270, 5630, 7210, 8890)) / 5
    out = (noise + metal * 0.5) * np.exp(-t * decay)
    out *= np.clip((seconds - t) * 5, 0, 1)
    return out.astype(np.float32)


class Mixer:
    def __init__(self):
        self.notes = ([karplus_strong(f) for f in SCALE]
                      + [drum_sound(f) for f in DRUM_FREQS]
                      + [cymbal_sound(d) for d in (2.0, 3.5)])
        self.voices = []  # [indice_nota, posizione]
        self.lock = threading.Lock()
        self.horn_freq = 0.0  # 0 = tromba muta
        self.horn_last, self.horn_phase, self.horn_amp = 440.0, 0.0, 0.0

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
        target = 1.0 if self.horn_freq else 0.0
        if target or self.horn_amp > 1e-3:
            self.horn_last = self.horn_freq or self.horn_last
            step = 2 * np.pi * self.horn_last / SR
            phase = self.horn_phase + step * np.arange(frames)
            self.horn_phase = (self.horn_phase + step * frames) % (2 * np.pi)
            end = self.horn_amp + (target - self.horn_amp) * min(1.0, frames / (SR * 0.03))
            tone = sum(np.sin(k * phase) / k ** 0.8 for k in range(1, 8))
            mix += (tone * np.linspace(self.horn_amp, end, frames) * 0.3).astype(np.float32)
            self.horn_amp = end
        outdata[:, 0] = np.clip(mix * 0.35, -1, 1)


def note_for_length(length, diagonal):
    """Corda corta = nota acuta."""
    t = np.clip((length / diagonal - 0.08) / 0.62, 0, 1)
    return int(round((1 - t) * (len(SCALE) - 1)))


def crosses(p, q, a, b):
    """True se il movimento p->q attraversa la corda a-b."""
    def side(o, u, v):
        return (u[0] - o[0]) * (v[1] - o[1]) - (u[1] - o[1]) * (v[0] - o[0])
    a, b = a - (b - a) * 0.05, b + (b - a) * 0.05  # corda un po' più lunga
    return side(a, b, p) * side(a, b, q) < 0 and side(p, q, a) * side(p, q, b) < 0


def shape_from_trace(trace, diagonal):
    """Riconosce un anello disegnato: tondo = tamburo, schiacciato = piatto."""
    if len(trace) < 10:
        return None
    pts = np.array(trace)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    w, h = hi - lo
    if w < 0.09 * diagonal or h < 0.015 * diagonal:
        return None
    x, y = pts[:, 0], pts[:, 1]
    area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    if np.linalg.norm(pts[0] - pts[-1]) > 0.35 * w or area < 0.45 * w * h:
        return None  # anello non chiuso o troppo irregolare
    center, rx = (lo + hi) / 2, w / 2
    size = w / diagonal
    if h / w < 0.5:
        return dict(kind="cymbal", center=center, rx=rx, ry=max(rx * 0.22, 14),
                    note=CYMBAL + (0 if size > 0.2 else 1), hit=0.0)
    note = DRUM + (0 if size > 0.25 else 1 if size > 0.16 else 2)
    ry = rx * 0.35
    top = center - (0, rx * 0.4)
    return dict(kind="drum", center=top, rx=rx, ry=ry, note=note, hit=0.0)


def strikes(prev, tip, pad):
    """True se il dito entra dall'alto nella superficie di tamburo o piatto."""
    if tip[1] - prev[1] < 3:  # serve un movimento verso il basso
        return False
    def inside(p):
        d = (p - pad["center"]) / (pad["rx"], pad["ry"])
        return d @ d <= 1.3  # un po' di tolleranza sul bordo
    if inside(prev):
        return False
    return any(inside(prev + (tip - prev) * t) for t in np.linspace(0.1, 1, 10))


def is_fist(pts):
    wrist = pts[0]
    return all(np.linalg.norm(pts[tip] - wrist) < np.linalg.norm(pts[tip - 2] - wrist)
               for tip in (8, 12, 16, 20))


def pinch_ratio(pts):
    size = np.linalg.norm(pts[9] - pts[0]) + 1e-6
    return np.linalg.norm(pts[4] - pts[8]) / size


class Smoother:
    """Filtro One Euro: toglie il tremolio a mano ferma, resta pronto se si muove."""
    def __init__(self, min_cutoff=1.5, beta=0.06):
        self.min_cutoff, self.beta = min_cutoff, beta
        self.prev = []  # (punti, velocità, istante)

    def __call__(self, hands, now):
        out, state, free = [], [], list(self.prev)
        for pts in hands:
            match = min(free, key=lambda s: np.linalg.norm(s[0][0] - pts[0]), default=None)
            if match and now - match[2] < 0.2 and np.linalg.norm(match[0][0] - pts[0]) < 250:
                free = [s for s in free if s is not match]
                old, vel, t0 = match
                dt = max(now - t0, 1e-3)
                def alpha(cutoff):
                    return 1 / (1 + 1 / (2 * np.pi * cutoff * dt))
                vel = vel + alpha(1.0) * ((pts - old) / dt - vel)
                speed = np.linalg.norm(vel, axis=1, keepdims=True)
                pts = old + alpha(self.min_cutoff + self.beta * speed) * (pts - old)
            else:
                vel = np.zeros_like(pts)
            out.append(pts)
            state.append((pts, vel, now))
        self.prev = state
        return out


class Instrument:
    def __init__(self, mixer):
        self.mixer = mixer
        self.strings = []  # dict: a, b, note, hit
        self.preview = None
        self.pads = []  # tamburi e piatti
        self.trace = []  # anello che si sta disegnando
        self.count, self.count_at = 0, 0.0  # mani che pizzicano
        self.blocked = False  # niente disegno finché non si aprono le dita
        self.order = []  # per annullare l'ultimo oggetto
        self.tips = []  # posizioni degli indici nel frame precedente
        self.pinching = False
        self.fist_since = None
        self.ready_at = 0.0

    def clear(self):
        self.strings.clear()
        self.pads.clear()
        self.order.clear()
        self.trace = []
        self.preview = None

    def undo(self):
        while self.order:
            items, obj = self.order.pop()
            for i, other in enumerate(items):
                if other is obj:
                    del items[i]
                    return

    def update(self, hands, diagonal, now):
        fists = [is_fist(h) for h in hands]
        if any(fists):
            self.fist_since = self.fist_since or now
            if now - self.fist_since > 1.0:
                self.clear()
        else:
            self.fist_since = None

        limit = PINCH_OFF if self.count else PINCH_ON
        pinched = [(h[4] + h[8]) / 2 for h, f in zip(hands, fists)
                   if not f and pinch_ratio(h) < limit]
        # ignora i pizzichi persi per pochi fotogrammi
        if len(pinched) < self.count and now - self.count_at < 0.12:
            return
        self.count, self.count_at = len(pinched), now

        if len(pinched) == 2:
            self.pinching = True
            self.blocked = True
            self.trace = []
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
                    self.order.append((self.strings, new))
                    self.ready_at = now + 0.6  # evita pizzicate involontarie
            self.preview = None

        if len(pinched) == 1:  # una sola mano che pizzica: disegna
            if not self.blocked:
                self.trace.append(pinched[0])
        else:
            pad = shape_from_trace(self.trace, diagonal)
            if pad:
                if len(self.pads) >= MAX_STRINGS:
                    del self.pads[0]
                self.pads.append(pad)
                self.order.append((self.pads, pad))
                self.ready_at = now + 0.6
            self.trace = []
            self.blocked = False

        tips = [h[8] for h, f in zip(hands, fists)
                if not f and pinch_ratio(h) >= PINCH_ON]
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
            for pad in self.pads:
                if now - pad["hit"] > 0.12 and strikes(prev, tip, pad):
                    pad["hit"] = now
                    self.mixer.play(pad["note"])
        self.tips = tips

    def draw(self, frame, hands, now):
        for pad in self.pads:
            age = now - pad["hit"]
            shake = np.sin(age * 60) * 8 * max(0, 1 - age * 2)
            c = (pad["center"] + (0, shake)).astype(int)
            axes = (int(pad["rx"]), int(pad["ry"]))
            lit = age < 0.2
            if pad["kind"] == "drum":
                depth = int(pad["rx"] * 0.8)
                bottom = (int(c[0]), int(c[1]) + depth)
                cv2.ellipse(frame, bottom, axes, 0, 0, 180, (60, 60, 220), 3, cv2.LINE_AA)
                for x in (c[0] - axes[0], c[0] + axes[0]):
                    cv2.line(frame, (int(x), int(c[1])), (int(x), int(c[1]) + depth),
                             (60, 60, 220), 3, cv2.LINE_AA)
                skin = (255, 255, 255) if lit else (190, 210, 230)
            else:
                skin = (120, 255, 255) if lit else (40, 190, 230)
            layer = frame.copy()
            cv2.ellipse(layer, c.tolist(), axes, 0, 0, 360, skin, -1, cv2.LINE_AA)
            cv2.addWeighted(layer, 0.45, frame, 0.55, 0, frame)
            cv2.ellipse(frame, c.tolist(), axes, 0, 0, 360, skin, 2, cv2.LINE_AA)
        if len(self.trace) > 1:
            cv2.polylines(frame, [np.array(self.trace).astype(np.int32)], False,
                          (0, 255, 0), 2, cv2.LINE_AA)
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
        cv2.putText(frame, "2 pizzichi: corda | 1 pizzico: disegna tamburo/piatto | Z: annulla | C/pugno: cancella | Q: esci",
                    (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)


def ensure_model(url, path):
    if not path.exists():
        print(f"Scarico {path.name} (solo al primo avvio)...")
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(path)


def open_audio(callback):
    """Su Windows prova WASAPI, con meno ritardo del driver predefinito."""
    options = dict(samplerate=SR, channels=1, dtype="float32",
                   latency="low", callback=callback)
    if sys.platform == "win32":
        for api in sd.query_hostapis():
            if "WASAPI" in api["name"] and api["default_output_device"] >= 0:
                try:
                    return sd.OutputStream(
                        device=api["default_output_device"],
                        extra_settings=sd.WasapiSettings(auto_convert=True), **options)
                except sd.PortAudioError as error:
                    print("WASAPI non disponibile:", error)
    return sd.OutputStream(**options)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0, help="indice della webcam")
    args = parser.parse_args()

    ensure_model(MODEL_URL, MODEL_PATH)
    ensure_model(FACE_URL, FACE_PATH)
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

    face_options = vision.FaceDetectorOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=FACE_PATH.read_bytes()),
        running_mode=vision.RunningMode.VIDEO)
    trumpet = Trumpet()

    mixer = Mixer()
    instrument = Instrument(mixer)
    smoother = Smoother()
    def effect(name):
        mixer.play({"web": CYMBAL + 1, "kick": DRUM}[name])

    games = {"2": Webs(effect), "3": Ball(effect)}
    mode = "1"
    previous = time.monotonic()
    start = time.monotonic()
    last_ms = -1

    with vision.HandLandmarker.create_from_options(options) as detector, \
            vision.FaceDetector.create_from_options(face_options) as faces, \
            open_audio(mixer.callback):
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)  # effetto specchio
            h, w = frame.shape[:2]
            now = time.monotonic()
            last_ms = max(last_ms + 1, int((now - start) * 1000))
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = detector.detect_for_video(image, last_ms)
            found = faces.detect_for_video(image, last_ms).detections
            if found:
                mouth = found[0].keypoints[3]
                trumpet.set_face(np.array((mouth.x * w, mouth.y * h)),
                                 found[0].bounding_box.width, now)
            hands = [np.array([(p.x * w, p.y * h) for p in hand])
                     for hand in result.hand_landmarks]
            hands = smoother(hands, now)
            dt, previous = now - previous, now
            if mode == "1":
                free_hands = trumpet.update(hands, now)
                mixer.horn_freq = trumpet.freq
                instrument.update(free_hands, float(np.hypot(w, h)), now)
                instrument.draw(frame, hands, now)
                cv2.putText(frame, trumpet.label, (15, 70), cv2.FONT_HERSHEY_SIMPLEX,
                            1.0, (0, 220, 255), 2, cv2.LINE_AA)
            else:
                mixer.horn_freq = 0.0
                game = games[mode]
                game.update(hands, (w, h), now, dt)
                game.draw(frame, now)
                help_text = {"2": "Chiudi e riapri la mano: ragnatela",
                             "3": "Indice e medio in basso: calcia"}[mode]
                cv2.putText(frame, help_text + " | C: cancella", (15, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(frame, "1: musica  2: ragnatele  3: pallone  Q: esci", (15, h - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow("Air Strings", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("c"):
                (instrument if mode == "1" else games[mode]).clear()
            if key in (ord("1"), ord("2"), ord("3")):
                mode = chr(key)
            if key == ord("z") and mode == "1":
                instrument.undo()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
