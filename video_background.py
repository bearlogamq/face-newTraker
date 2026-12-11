"""Loop an optional video against the scene clock."""

import math

import cv2

from frame_size import HEIGHT, WIDTH


class VideoBackground:
    def __init__(self, path):
        self.capture = cv2.VideoCapture(str(path)) if path.is_file() else None
        self.current = None
        self.index = -1
        if self.capture is None:
            return
        self.fps = self.capture.get(cv2.CAP_PROP_FPS)
        count = self.capture.get(cv2.CAP_PROP_FRAME_COUNT)
        if not math.isfinite(self.fps) or self.fps <= 0 or not math.isfinite(count) or count < 1:
            self.close()
            return
        self.count = int(count)

    def frame(self, elapsed):
        if self.capture is None:
            return None
        target = int(elapsed * self.fps) % self.count
        if self.index == target:
            return self.current
        if target < self.index or target - self.index > 4:
            if not self.capture.set(cv2.CAP_PROP_POS_FRAMES, target):
                self.close()
                return None
        else:
            for _ in range(self.index + 1, target):
                if not self.capture.grab():
                    self.close()
                    return None
        ok, image = self.capture.read()
        if not ok:
            self.close()
            return None
        height, width = image.shape[:2]
        crop_width = min(width, max(1, round(height * WIDTH / HEIGHT)))
        crop_height = min(height, max(1, round(width * HEIGHT / WIDTH)))
        x, y = (width - crop_width) // 2, (height - crop_height) // 2
        cropped = image[y:y+crop_height, x:x+crop_width]
        interpolation = cv2.INTER_AREA if crop_width >= WIDTH else cv2.INTER_LINEAR
        frame = cv2.resize(cropped, (WIDTH, HEIGHT), interpolation=interpolation)
        self.current = cv2.convertScaleAbs(frame, alpha=.72)
        self.index = target
        return self.current

    def close(self):
        if self.capture is not None:
            self.capture.release()
            self.capture = None
        self.current = None
        self.index = -1
