"""Map tracked facial landmarks and expressions to avatar motion."""

import math
from pathlib import Path

import numpy as np


MODEL_DIR = Path(__file__).resolve().parent / "models"
TRACKER_MODEL = MODEL_DIR / "face_landmarker.task"
PREVIEW_LANDMARKS = (
    # Face outline, left and right eye and brows, nose, and lips.
    10, 338, 332, 251, 356, 323, 288, 365, 377, 152, 148, 136, 58, 93,
    127, 21, 103, 109, 33, 161, 159, 157, 133, 153, 145, 163, 468,
    362, 384, 386, 388, 263, 390, 374, 380, 473, 70, 63, 105, 66, 107,
    336, 296, 334, 293, 300, 168, 6, 197, 195, 4, 1, 2, 98, 97, 326, 327,
    61, 40, 37, 0, 267, 270, 291, 321, 314, 17, 84, 91, 78, 82, 13,
    312, 308, 317, 14, 87,
)
GAZE_CHANNELS = tuple(
    f"eyeLook{direction}{eye}"
    for eye in ("Left", "Right")
    for direction in ("In", "Out", "Up", "Down")
)
PORTRAIT_POSE_LIMITS = np.array((.62, 1.05, .62))


def pose_rotation(pose):
    cp, cy, cr = np.cos(pose)
    sp, sy, sr = np.sin(pose)
    return np.array([
        (cy * cr, sp * sy * cr - cp * sr, cp * sy * cr + sp * sr),
        (cy * sr, sp * sy * sr + cp * cr, cp * sy * sr - sp * cr),
        (-sy, sp * cy, cp * cy),
    ])


def rotation_angles(r):
    return np.array((math.atan2(r[2, 1], r[2, 2]),
                     math.atan2(-r[2, 0], math.hypot(r[0, 0], r[1, 0])),
                     math.atan2(r[1, 0], r[0, 0])))


def gaze_offsets(expressions):
    """Convert MediaPipe gaze scores to screen-relative shifts in atlas pixels."""
    get = expressions.get
    right_x = get("eyeLookInRight", 0) - get("eyeLookOutRight", 0)
    left_x = get("eyeLookOutLeft", 0) - get("eyeLookInLeft", 0)
    right_y = get("eyeLookDownRight", 0) - get("eyeLookUpRight", 0)
    left_y = get("eyeLookDownLeft", 0) - get("eyeLookUpLeft", 0)
    horizontal = (right_x + left_x) / 2
    vertical = (right_y + left_y) / 2

    def offset(x, y, blink):
        x = max(-1, min(1, .75 * horizontal + .25 * x))
        y = max(-1, min(1, .75 * vertical + .25 * y))
        # Neutral readings vary slightly. A soft dead zone keeps the eyes still.
        dx = math.copysign(max(0, abs(x) - .16), x) * 8
        dy = math.copysign(max(0, abs(y) - .20), y) * 4
        open_eye = (1 - min(1.0, blink)) ** 2
        return (dx * open_eye, dy * open_eye)

    return (offset(right_x, right_y, get("eyeBlinkRight", 0)),
            offset(left_x, left_y, get("eyeBlinkLeft", 0)))


def smooth_pose(current, target, dt):
    """Damp small tracking noise while letting deliberate turns catch up."""
    error = target - current
    rate = np.clip(11 + 31 * np.abs(error), 11, 27)
    return current + error * -np.expm1(-rate * dt)


class PoseFilter:
    """Adapt damping to motion on distinct camera samples."""

    def __init__(self):
        self.timestamp = None
        self.raw = np.zeros(3)
        self.pose = np.zeros(3)
        self.velocity = np.zeros(3)

    def reset(self):
        self.timestamp = None
        self.velocity.fill(0)

    def sample(self, target, timestamp):
        dt = timestamp - self.timestamp if self.timestamp is not None else .3
        if dt <= 0:
            return self.pose
        if dt >= .25:
            self.pose = target.copy()
            self.velocity.fill(0)
        else:
            velocity = np.clip((target - self.raw) / dt, -8, 8)
            self.velocity += (velocity-self.velocity) * -math.expm1(-2*math.pi*3.0*dt)
            cutoff = 2.0 + .84*np.abs(self.velocity)
            delta = np.clip(target-self.pose, -9*dt, 9*dt)
            self.pose += delta * -np.expm1(-2*math.pi*cutoff*dt)
        self.raw = target.copy()
        self.timestamp = timestamp
        return self.pose


class ShoulderMotion:
    """Critically damped follow-through without shoulder rebound."""

    def __init__(self):
        self.pose = np.zeros(5)
        self.velocity = np.zeros(5)

    def update(self, head, x, y, dt):
        target = np.array((*head, x, y))
        lag = self.pose-target
        rate = 9.0
        impulse = self.velocity+rate*lag
        decay = math.exp(-rate*dt)
        self.pose = target + (lag+impulse*dt)*decay
        self.velocity = (self.velocity-rate*impulse*dt)*decay


def face_controls(result):
    """Map one tracked face to bounded rotation and expression weights."""
    if not result.facial_transformation_matrixes:
        return None
    pose = rotation_angles(result.facial_transformation_matrixes[0])
    scores = {}
    if result.face_blendshapes:
        scores = {item.category_name: float(item.score) for item in result.face_blendshapes[0]}
    return pose, scores
