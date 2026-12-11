"""Run face newTraker, the camera-controlled ASCII avatar."""

from contextlib import contextmanager
from dataclasses import dataclass
import math
import os
from pathlib import Path
import random
import sys
import threading
import time
import urllib.request

import cv2
import numpy as np

from frame_size import WIDTH, HEIGHT
from avatar_scene import AvatarScene
from face_motion import (GAZE_CHANNELS, PREVIEW_LANDMARKS, TRACKER_MODEL,
                         PoseFilter, ShoulderMotion, face_controls, smooth_pose)
from face_calibration import FaceCalibration
from ascii_character import AsciiEffects
from hud_menu import HudMenu

# MediaPipe menulis banyak log ke stderr; redam sebelum library-nya dimuat.
os.environ.setdefault("GLOG_minloglevel", "2")

TITLE = "face newTraker"
FRAME_INTERVAL = 1 / 60

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")
MODEL_NAME = "hand_landmarker.task"


@contextmanager
def frame_waiter():
    # Python 3.10 on Windows can round a 4 ms sleep up to a full 15.6 ms
    # scheduler tick. Newer Pythons use a high-resolution waitable timer.
    if sys.platform != "win32" or sys.version_info >= (3, 11):
        yield time.sleep
        return
    import ctypes as ct
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateWaitableTimerExW
    create.argtypes = (ct.c_void_p, ct.c_wchar_p, ct.c_uint32, ct.c_uint32)
    create.restype = ct.c_void_p
    # CREATE_WAITABLE_TIMER_HIGH_RESOLUTION; SYNCHRONIZE | TIMER_MODIFY_STATE.
    handle = create(None, None, 2, 0x100002)
    if not handle:
        yield time.sleep
        return
    timer = ct.c_void_p(handle)

    def wait(seconds):
        # Relative deadlines are negative and expressed in 100-nanosecond units.
        due = ct.c_int64(-max(1, round(seconds * 10_000_000)))
        if kernel.SetWaitableTimer(timer, ct.byref(due), 0, None, None, False):
            kernel.WaitForSingleObject(timer, 0xFFFFFFFF)
        else:
            time.sleep(seconds)

    try:
        yield wait
    finally:
        kernel.CloseHandle(timer)


@dataclass
class Axis:
    value: float
    speed: float = 0.0

    def follow(self, target, rate, dt):
        delta = self.value - target
        impulse = self.speed + rate * delta
        decay = math.exp(-rate * dt)
        self.value = target + (delta + impulse * dt) * decay
        self.speed = (self.speed - rate * impulse * dt) * decay

    def track(self, target, rate, dt):
        # Closed-form underdamped spring. A damping ratio of 0.80 produces
        # about 1.5% overshoot on a cursor jump, independent of sample rate.
        decay_rate = 0.80 * rate
        frequency = 0.60 * rate
        decay = math.exp(-decay_rate * dt)
        cosine = math.cos(frequency * dt)
        sine_term = math.sin(frequency * dt) / frequency
        offset = self.value - target
        self.value = target + decay * (offset * cosine + (self.speed + decay_rate * offset) * sine_term)
        self.speed = decay * (self.speed * cosine - (decay_rate * self.speed + rate * rate * offset) * sine_term)
        if abs(self.value) > 1:
            self.value = math.copysign(1.0, self.value)
            if self.speed * self.value > 0:
                self.speed = 0.0


class Movement:
    def __init__(self):
        self.x, self.y = Axis(-0.16), Axis(-0.05)
        self.elapsed = 0.0
        self.gaze = (self.x.value, self.y.value)
        self.next_fixation = 1.1
        self.pointer = self.gaze
        self.last_move = -math.inf
        self.attention = 0.0

    def look(self, x, y):
        self.pointer = (max(-1, min(1, x)), max(-1, min(1, y)))
        self.last_move = self.elapsed

    def _interactive(self, dt):
        t = self.elapsed
        if t >= self.next_fixation:
            if random.random() < 0.45:
                self.gaze = (max(-0.8, min(0.8, self.gaze[0] + random.uniform(-0.08, 0.08))),
                             max(-0.65, min(0.65, self.gaze[1] + random.uniform(-0.055, 0.055))))
            else:
                self.gaze = (random.triangular(-0.92, 0.92, 0), random.triangular(-0.57, 0.57, 0))
            self.next_fixation = t + random.uniform(0.48, 2.65)
        tracking = t - self.last_move < 3
        self.attention += (float(tracking) - self.attention) * -math.expm1(-dt * (23 if tracking else 1.45))
        a = self.attention
        idle_x = self.gaze[0] + 0.009 * math.sin(t * 1.8) + 0.004 * math.sin(t * 4.7)
        idle_y = self.gaze[1] + 0.007 * math.sin(t * 1.17 + 2.1) + 0.003 * math.sin(t * 3.6)
        px, py = self.pointer
        if tracking:
            # Fixational drift emerges as the gaze settles. The target remains
            # anchored through a rapid sweep or at the edge of its angular range.
            rest = 1 - math.exp(-6 * max(0.0, t - self.last_move - 0.14))
            dx = 0.0055 * math.sin(2.3 * t + 0.7) + 0.0025 * math.sin(5.1 * t)
            dy = 0.0048 * math.sin(1.7 * t + 1.9) + 0.0028 * math.sin(4.3 * t + 0.3)
            px += dx * rest * (1 - abs(px))
            py += dy * rest * (1 - abs(py))
            self.x.track(idle_x * (1 - a) + px * a, 24 + 6 * a, dt)
            self.y.track(idle_y * (1 - a) + py * a, 23 + 7 * a, dt)
        else:
            self.x.follow(idle_x * (1 - a) + px * a, 24 + 6 * a, dt)
            self.y.follow(idle_y * (1 - a) + py * a, 23 + 7 * a, dt)

    def update(self, dt):
        self.elapsed += dt
        self._interactive(dt)
# ---------------------------------------------------------------------------
# Pelacakan tangan (MediaPipe HandLandmarker) + tahan gelap
# ---------------------------------------------------------------------------

def enhance_for_dark(frame, night=False):
    """Angkat bayangan frame gelap sebelum dikasih ke MediaPipe.

    Triknya dua lapis:
      1. Koreksi gamma (gamma < 1) — mengangkat area gelap jauh lebih
         kuat daripada area terang, jadi tangan yang remang jadi kelihatan.
      2. CLAHE di channel L (LAB) — kontras lokal, supaya tepi telapak /
         jari tetap kebaca meski cahayanya tidak rata.
    Mengembalikan (frame_hasil, rata-rata_kecerahan_0-255).
    Di ruangan terang, gambar hampir tidak berubah.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    mean = float(gray.mean())
    if night:
        gamma, clip = 0.40, 3.5
    elif mean < 45:
        gamma, clip = 0.45, 3.0
    elif mean < 80:
        gamma, clip = 0.55, 2.5
    elif mean < 120:
        gamma, clip = 0.70, 2.0
    else:
        gamma, clip = 1.0, 1.2
    if gamma != 1.0:
        lut = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)], dtype=np.uint8)
        frame = cv2.LUT(frame, lut)
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    lightness, a, b = cv2.split(lab)
    lightness = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(lightness)
    enhanced = cv2.cvtColor(cv2.merge((lightness, a, b)), cv2.COLOR_LAB2BGR)
    return enhanced, mean


def ensure_model():
    """Unduh hand_landmarker.task sekali saja kalau belum ada di folder script."""
    here = Path(__file__).resolve().parent
    path = here / MODEL_NAME
    if path.exists() and path.stat().st_size > 1_000_000:
        return path
    print(f"Mengunduh model tangan ({MODEL_NAME}, ~7,8 MB)...", flush=True)
    for attempt in range(1, 4):
        try:
            urllib.request.urlretrieve(MODEL_URL, path)
            if path.stat().st_size > 1_000_000:
                print("Model tangan siap.", flush=True)
                return path
        except Exception as exc:  # noqa: BLE001 - jaringan putus, coba lagi
            print(f"  percobaan {attempt} gagal: {exc}", flush=True)
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
            time.sleep(1)
    print("Gagal mengunduh model otomatis. Unduh manual dari:", flush=True)
    print("  " + MODEL_URL, flush=True)
    print(f"lalu letakkan file {MODEL_NAME} di folder yang sama dengan script ini.", flush=True)
    return None


class HandTracker(threading.Thread):
    """Baca webcam di thread sendiri supaya render mata tetap 60 FPS.

    Setiap frame: cerminkan (mirror) -> perbaiki gambar gelap ->
    deteksi tangan (MediaPipe Tasks) -> tulis hasilnya ke `state`.
    Thread ini TIDAK PERNAH menyentuh Movement secara langsung; main
    thread yang membaca `state` dan memanggil motion.look() dst.
    """

    # Indeks landmark MediaPipe (21 titik):
    #   0 pergelangan, 4 ujung jempol, 8 ujung telunjuk,
    #   9 pangkal jari tengah (= tengah telapak, paling stabil),
    #   12/16/20 ujung jari tengah/manis/kelingking.
    FINGERTIPS = (8, 12, 16, 20)

    def __init__(self, state, lock, camera_index=0, track_face=False):
        super().__init__(daemon=True)
        self.state = state
        self.lock = lock
        self.camera_index = camera_index
        self.track_face = track_face
        self.stop_event = threading.Event()
        self.night = False
        self.enabled = True
        self.input_mode = None
        self._sx = self._sy = None
        self._pinched = False
        self._last_fist = 0.0
        self._last_ts = 0

    @staticmethod
    def _dist(a, b):
        return math.hypot(a.x - b.x, a.y - b.y)

    @staticmethod
    def _remap(v, lo=0.15, hi=0.85):
        # Tangan jarang sampai ke tepi frame; petakan area tengah 15%-85%
        # ke seluruh rentang tatapan [-1, 1] supaya gerakan kecil cukup.
        return max(-1.0, min(1.0, 2.0 * (v - lo) / (hi - lo) - 1.0))

    def _set_state(self, **kw):
        with self.lock:
            self.state.update(kw)

    def _handle_hand(self, lm, preview, mean):
        palm = self._dist(lm[0], lm[9]) or 0.05
        tx, ty = lm[9].x, lm[9].y
        if self._sx is None:
            self._sx, self._sy = tx, ty
        else:
            self._sx += (tx - self._sx) * 0.35
            self._sy += (ty - self._sy) * 0.35
        gaze = (self._remap(self._sx), self._remap(self._sy))
        now = time.monotonic()
        # Cubit: ujung jempol menempel ujung telunjuk (relatif ke ukuran telapak).
        pinch_threshold = 0.52 if self._pinched else 0.45
        self._pinched = self._dist(lm[4], lm[8]) < pinch_threshold * palm
        # Kepalan: semua ujung jari menekuk dekat ke pergelangan.
        fist = all(self._dist(lm[t], lm[0]) < 1.30 * palm for t in self.FINGERTIPS)
        do_glitch = fist and now - self._last_fist > 1.5
        if do_glitch:
            self._last_fist = now
        pts = [(round(p.x * 220), round(p.y * 165)) for p in lm]
        self._set_state(present=True, gaze=gaze, pinch=self._pinched, glitch=do_glitch,
                        preview=preview, brightness=mean, landmarks=pts,
                        last_seen=now)

    def run(self):
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import vision as mp_vision
        except Exception as exc:  # noqa: BLE001 - mediapipe belum terinstall
            self._set_state(error=f"mediapipe tidak bisa diimpor ({exc}). Jalankan: pip install mediapipe")
            return
        model = ensure_model()
        if model is None:
            self._set_state(error="Model hand_landmarker.task tidak ada dan gagal diunduh.")
            return
        cap = cv2.VideoCapture(self.camera_index)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # jangan antre frame lama
        if not cap.isOpened():
            self._set_state(error=f"Tidak bisa membuka kamera (index {self.camera_index}). "
                                  "Tutup aplikasi lain yang memakai kamera.")
            return
        options = mp_vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5)
        try:
            landmarker = mp_vision.HandLandmarker.create_from_options(options)
        except Exception as exc:  # noqa: BLE001 - model rusak / lib hilang
            cap.release()
            self._set_state(error=f"Gagal membuat HandLandmarker: {exc}")
            return
        try:
            face_tracker = None
            if self.track_face and TRACKER_MODEL.is_file():
                try:
                    face_tracker = mp_vision.FaceLandmarker.create_from_options(
                        mp_vision.FaceLandmarkerOptions(
                            base_options=mp.tasks.BaseOptions(model_asset_path=str(TRACKER_MODEL)),
                            running_mode=mp_vision.RunningMode.VIDEO,
                            output_face_blendshapes=True,
                            output_facial_transformation_matrixes=True))
                except (RuntimeError, ValueError) as exc:
                    print(f"Could not start face tracking: {exc}", flush=True)
            next_face_ts = 0
            while not self.stop_event.is_set():
                ok, frame = cap.read()
                if not ok:
                    time.sleep(0.05)
                    continue
                frame = cv2.flip(frame, 1)  # mirror: tangan kanan di layar = kanan
                enhanced, mean = enhance_for_dark(frame, night=self.night)
                preview = cv2.resize(enhanced, (220, 165))
                mode = self.input_mode
                track_hand = self.enabled and mode != "Face"
                track_face = face_tracker is not None and mode != "Hand"
                if not track_hand and not track_face:
                    self._pinched = False
                    self._set_state(present=False, preview=preview,
                                    brightness=mean, landmarks=None)
                    time.sleep(0.05)
                    continue
                rgb = cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB,
                                 data=np.ascontiguousarray(rgb))
                ts = int(time.monotonic() * 1000)
                if ts <= self._last_ts:
                    ts = self._last_ts + 1
                self._last_ts = ts
                if track_face and ts >= next_face_ts:
                    next_face_ts = ts + 30
                    try:
                        result = face_tracker.detect_for_video(image, ts)
                        face = face_controls(result)
                    except (RuntimeError, ValueError):
                        face = None
                    if face is not None:
                        points = result.face_landmarks[0]
                        dots = (points[index] for index in PREVIEW_LANDMARKS if index < len(points))
                        self._set_state(face=face, face_seen=time.monotonic(),
                                        face_points=tuple((p.x, p.y) for p in dots))
                    else:
                        self._set_state(face_points=())
                if not track_hand:
                    self._pinched = False
                    self._sx = self._sy = None
                    self._set_state(present=False, preview=preview, brightness=mean, landmarks=None)
                    continue
                try:
                    result = landmarker.detect_for_video(image, ts)
                except Exception:  # noqa: BLE001 - frame rusak, lewati saja
                    continue
                if result.hand_landmarks:
                    self._handle_hand(result.hand_landmarks[0], preview, mean)
                else:
                    self._pinched = False
                    self._set_state(present=False, preview=preview,
                                    brightness=mean, landmarks=None)
        finally:
            cap.release()
            if face_tracker is not None:
                face_tracker.close()
            try:
                landmarker.close()
            except Exception:  # noqa: BLE001 - sudah ditutup / tidak ada
                pass


# ---------------------------------------------------------------------------
# HUD + loop utama (berbasis play() asli, ditambah konsumsi hand tracking)
# ---------------------------------------------------------------------------

HOTKEYS = (
    "G - ASCII Pulse",
    "E - ASCII Echo",
    "J - Character Glitch",
    "C - Calibrate Face",
    "Space - Pause / Resume",
    "Escape or Q - Exit",
)
PULSE_KEYS = {ord(key) for key in "gGпП"} | {0xCF, 0xEF}
ECHO_KEYS = {ord(key) for key in "eEуУ"} | {0xD3, 0xF3}
CHARACTER_GLITCH_KEYS = {ord(key) for key in "jJоО"} | {0xCE, 0xEE}
CALIBRATION_KEYS = {ord(key) for key in "cCсС"} | {0xD1, 0xF1}

def _hud(frame, state, fps, camera_input, control, calibration_message, menu, effects):
    """Draw tracking status, controls, and the active camera landmarks."""
    mean = state["brightness"]
    status, color = ("Input Camera", (0, 200, 0)) if camera_input else ("Input Mouse", (0, 165, 255))
    dark = "GELAP — enhancement AKTIF" if mean < 80 else ("redup" if mean < 120 else "terang")
    info = f"cahaya: {mean:.0f} ({dark})   FPS: {fps:.0f}"
    for text, y, scale, col in ((status, 28, 0.55, color), (info, 52, 0.45, (200, 200, 200))):
        cv2.putText(frame, text, (16, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (10, 10, 10), 3, cv2.LINE_AA)
        cv2.putText(frame, text, (16, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, 1, cv2.LINE_AA)
    if calibration_message:
        cv2.putText(frame, calibration_message, (16, 75), cv2.FONT_HERSHEY_SIMPLEX,
                    .44, (191, 224, 240), 1, cv2.LINE_AA)
    menu.draw(frame, HOTKEYS, control, effects)
    preview = state["preview"]
    if preview is not None:
        h, w = frame.shape[:2]
        ph, pw = preview.shape[:2]
        x0, y0 = w - pw - 12, h - ph - 12
        frame[y0:y0 + ph, x0:x0 + pw] = preview
        image = frame[y0:y0 + ph, x0:x0 + pw]
        if control == "Face":
            for nx, ny in state.get("face_points", ()):
                px, py = round(nx * (pw - 1)), round(ny * (ph - 1))
                if 0 <= px < pw and 0 <= py < ph:
                    cv2.circle(image, (px, py), 1, (0, 0, 255), -1, cv2.LINE_AA)
        else:
            for lx, ly in state["landmarks"] or ():
                cv2.circle(image, (lx, ly), 3, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.rectangle(frame, (x0, y0), (x0 + pw, y0 + ph), (0, 0, 255), 2)
        cv2.putText(frame, "Camera", (x0 + 6, y0 + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)


def play(wait):
    motion = Movement()
    scene = AvatarScene()
    pinch = 0.0
    face_pose = np.zeros(3)
    pose_filter = PoseFilter()
    shoulders = ShoulderMotion()
    expressions = {}
    expression_names = tuple(scene.head_renderer.asset.names) + GAZE_CHANNELS
    rates = {name: 20 if name in GAZE_CHANNELS else 15 if name.startswith("brow") else 22
             for name in expression_names}
    paused = False
    control = "Face"
    calibration = FaceCalibration()
    calibration_message = ""
    calibration_message_until = 0.0
    control_changed = False
    effect_was_visible = False
    ascii_effects = AsciiEffects()
    menu = HudMenu()

    # --- hand tracking: state dibagi antara thread kamera & thread utama.
    hand_state = {"present": False, "gaze": (0.0, 0.0),
                  "pinch": False, "glitch": False, "preview": None,
                  "brightness": 0.0, "landmarks": None, "last_seen": 0.0,
                  "face": None, "face_seen": 0.0, "face_points": (), "error": None}
    hand_lock = threading.Lock()
    tracker = HandTracker(hand_state, hand_lock, track_face=True)
    tracker.input_mode = control
    tracker.start()
    hud = {"state": dict(hand_state), "fps": 0.0, "night": False,
           "camera_input": False}

    def on_mouse(event, x, y, flags, userdata):
        nonlocal control, control_changed
        consumed, changed, selected = menu.pointer(event, x, y, True, ascii_effects, flags)
        if isinstance(selected,tuple):
            page,field,value = selected
            ascii_effects.set_value(page,field,value,motion.elapsed)
            changed = True
        elif selected is not None and selected != control:
            control, changed = selected, True
        control_changed |= changed
        if consumed or paused:
            return
        if event in (cv2.EVENT_MOUSEMOVE, cv2.EVENT_LBUTTONDOWN):
            motion.look(2 * x / WIDTH - 1, 2 * y / HEIGHT - 1)

    def draw(pulse=0.0, echo=0.0, character_glitch=0.0):
        rain = ascii_effects.rain
        frame = scene.render(motion.x.value, motion.y.value, face_pose, expressions,
                             pinch, shoulders.pose, ripple=pulse, echo=echo,
                             time_seconds=motion.elapsed, rain=rain.enabled, glitch=character_glitch,
                             patterns=ascii_effects.patterns,
                             rain_params=(ascii_effects.rain_clock, rain.density, rain.brightness))
        _hud(frame, hud["state"], hud["fps"], hud["camera_input"], control,
             calibration_message, menu, ascii_effects)
        cv2.imshow(TITLE, frame)

    cv2.namedWindow(TITLE, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    try:
        cv2.resizeWindow(TITLE, WIDTH, HEIGHT)
        motion.update(0)
        draw()
        cv2.setMouseCallback(TITLE, on_mouse)
        print("face newTraker is running. Open Menu > Hotkeys for controls.", flush=True)
        previous = time.perf_counter()
        deadline = previous
        seen_visible = False
        while True:
            key = cv2.waitKeyEx(1)
            visible = cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE)
            if visible >= 1:
                seen_visible = True
            # Hanya anggap jendela ditutup kalau sebelumnya sempat terlihat:
            # di sebagian setup Windows, properti ini sempat 0/-1 tepat
            # setelah jendela dibuat, dan loop langsung berhenti padahal
            # program baru saja jalan.
            if key in (27, ord("q"), ord("Q")) or (seen_visible and visible < 1):
                break
            now = time.perf_counter()
            if key == 32:
                paused = not paused
            elif key in PULSE_KEYS:
                ascii_effects.trigger("Pulse", now, motion.elapsed)
            elif key in ECHO_KEYS:
                ascii_effects.trigger("Echo", now, motion.elapsed)
            elif key in CHARACTER_GLITCH_KEYS:
                ascii_effects.trigger("Glitch", now, motion.elapsed)
            elif key in (ord("h"), ord("H")):
                control = "Face" if control == "Hand" else "Hand"
                control_changed = True
            elif not paused and key in (ord("n"), ord("N")):
                hud["night"] = not hud["night"]
                tracker.night = hud["night"]
                print("Night mode:", "ON — enhancement gelap maksimal" if hud["night"] else "OFF", flush=True)
            if calibration.started is not None and (paused or control != "Face"):
                calibration.cancel()
                calibration_message = ""
            if key in CALIBRATION_KEYS and calibration.started is None:
                if control == "Face" and not paused:
                    calibration.start(now)
                    calibration_message = "Look straight and hold"
                else:
                    calibration_message = "Resume to calibrate" if paused else "Select Face first"
                calibration_message_until = now + 2.5
                control_changed = True
            elif calibration_message and now >= calibration_message_until:
                calibration_message = ""
                control_changed = True
            dt = min(now - previous, 0.075)
            tracker.input_mode = control
            if not paused:
                # Konsumsi hasil thread kamera (sekali per frame, lalu bersihkan flag).
                with hand_lock:
                    hs = dict(hand_state)
                    hand_state["glitch"] = False
                hud["state"] = hs
                hud["fps"] += (1.0 / max(dt, 1e-3) - hud["fps"]) * 0.05
                live_hand = (control == "Hand" and hs["present"]
                             and now - hs["last_seen"] < 0.3)
                tracked_face = hs["face"] if now - hs["face_seen"] < .3 else None
                live_face = tracked_face if control == "Face" else None
                if tracked_face is None:
                    hs["face_points"] = ()
                hud["camera_input"] = live_hand or live_face is not None
                result = calibration.update(now, hs["face_seen"], live_face)
                if result:
                    calibration_message = result
                    calibration_message_until = now + 2.5
                    pose_filter.reset()
                target_pose, scores = live_face if live_face is not None else (np.zeros(3), {})
                if live_face is not None:
                    if pose_filter.timestamp != hs["face_seen"]:
                        pose_filter.sample(calibration.apply_pose(target_pose),hs["face_seen"])
                    target_pose = pose_filter.pose
                elif pose_filter.timestamp is not None:
                    pose_filter.reset()
                face_pose = smooth_pose(face_pose, target_pose, dt)
                responses = {rate: -math.expm1(-rate*dt) for rate in (15,20,22,32,55)}
                for name in expression_names:
                    current = expressions.get(name, 0.0)
                    target = scores[name] - calibration.gaze.get(name, 0.0) if name in scores else 0.0
                    speed = (55 if target > current else 32) if name.startswith("eyeBlink") else rates[name]
                    expressions[name] = current + (target-current)*responses[speed]
                step = dt / 0.45
                pinch_target = float(live_hand and hs["pinch"])
                pinch += min(step, max(-step, pinch_target - pinch))
                if live_hand:
                    motion.look(*hs["gaze"])
                    if hs["glitch"]:
                        ascii_effects.trigger("Pulse", now, motion.elapsed)
                elif live_face is not None:
                    motion.look(0, 0)
                motion.update(dt)
                shoulders.update(face_pose, motion.x.value, motion.y.value, dt)
            pulse, echo, character_glitch = ascii_effects.levels(now, motion.elapsed, not paused)
            effect_visible = max(pulse, echo, character_glitch) > 0
            if not paused or effect_visible or effect_was_visible or control_changed:
                draw(pulse, echo, character_glitch)
            control_changed = False
            effect_was_visible = effect_visible
            previous = now
            # Pace presentation against one monotonic clock. Variations in rendering
            # time do not accumulate as drift over the course of a motion sequence.
            deadline = max(deadline + FRAME_INTERVAL, time.perf_counter())
            remaining = deadline - time.perf_counter()
            if remaining > 0:
                wait(remaining)
    finally:
        tracker.stop_event.set()
        tracker.join(timeout=2)
        cv2.destroyAllWindows()
        scene.close()


def run():
    with frame_waiter() as wait:
        play(wait)


if __name__ == "__main__":
    run()
