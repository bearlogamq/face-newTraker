"""Capture and remember a neutral head pose and gaze for the local camera."""

import json
import os
from pathlib import Path
import tempfile

import numpy as np

from face_motion import GAZE_CHANNELS, PORTRAIT_POSE_LIMITS, pose_rotation, rotation_angles


CALIBRATION_FILE = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "face newTraker" / "face-calibration.json"
CAPTURE_SECONDS = .72


class FaceCalibration:
    def __init__(self, path=CALIBRATION_FILE):
        self.path = path
        self.rotation = None
        self.gaze = {}
        self.started = None
        self.samples = []
        self.last_sample = -1.0
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            pose = np.asarray(data["pose"], dtype=float)
            gaze = np.asarray(data["gaze"], dtype=float)
            if (pose.shape == (3,) and gaze.shape == (len(GAZE_CHANNELS),)
                    and np.isfinite(pose).all() and np.isfinite(gaze).all()
                    and np.max(np.abs(pose)) <= np.pi and np.all((gaze >= 0) & (gaze <= 1))):
                self._set(pose, gaze)
        except (OSError, ValueError, TypeError, KeyError):
            pass

    def _set(self, pose, gaze):
        self.rotation = pose_rotation(pose)
        self.gaze = dict(zip(GAZE_CHANNELS, gaze))

    def start(self, now):
        self.started = now
        self.samples.clear()
        self.last_sample = -1.0

    def cancel(self):
        self.started = None
        self.samples.clear()

    def update(self, now, timestamp, face):
        if self.started is None:
            return None
        if face is not None and timestamp >= self.started and timestamp > self.last_sample:
            self.last_sample = timestamp
            pose, scores = face
            if (all(name in scores for name in GAZE_CHANNELS)
                    and max(scores.get("eyeBlinkLeft", 0), scores.get("eyeBlinkRight", 0)) < .35):
                self.samples.append((*pose, *(scores[name] for name in GAZE_CHANNELS)))
        if now - self.started < CAPTURE_SECONDS:
            return None
        samples = np.asarray(self.samples)
        self.cancel()
        if len(samples) < 6:
            return "Retry with eyes visible"
        movement = np.ptp(np.percentile(samples[:, :3], (10, 90), axis=0), axis=0)
        if np.max(movement) > .10:
            return "Hold still and retry"
        median = np.median(samples, axis=0)
        pose, gaze = median[:3], median[3:]
        self._set(pose, gaze)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", delete=False,
                                                 dir=self.path.parent, suffix=".tmp") as stream:
                    temporary = Path(stream.name)
                    json.dump({"pose": pose.tolist(), "gaze": gaze.tolist()}, stream)
                temporary.replace(self.path)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
        except OSError:
            return "Set for this session"
        return "Calibration saved"

    def apply_pose(self, pose):
        if self.rotation is not None:
            pose = rotation_angles(pose_rotation(pose) @ self.rotation.T)
        return np.clip(pose, -PORTRAIT_POSE_LIMITS, PORTRAIT_POSE_LIMITS)
