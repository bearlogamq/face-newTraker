"""Composite the 3D avatar, background, and ASCII effects."""

from pathlib import Path

import cv2
import numpy as np

from ascii_character import AsciiCharacter
from frame_size import HEIGHT, WIDTH
from head_renderer import HeadRenderer
from video_background import VideoBackground


VIDEO_BACKGROUND = Path(__file__).resolve().parent / "backgrounds" / "ascii-video.mp4"


def _ascii_background(image):
    """Turn procedural shading into a grid of coloured ASCII characters."""
    cell_w, cell_h = 8, 12
    columns, rows = WIDTH // cell_w, (HEIGHT + cell_h - 1) // cell_h
    size = (columns, rows)
    colors = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    tiles = []
    for symbol in " .,:-+*ox%#@":
        tile = np.zeros((cell_h, cell_w), dtype=np.uint8)
        cv2.putText(tile, symbol, (0, 9), cv2.FONT_HERSHEY_PLAIN, .64, 255, 1, cv2.LINE_AA)
        tiles.append(tile)
    atlas = np.stack(sorted(tiles, key=np.sum))
    luminance = cv2.cvtColor(colors, cv2.COLOR_BGR2GRAY) / 255
    indexes = np.rint(luminance ** .85 * (len(atlas) - 1)).astype(np.intp)
    ink = atlas[indexes].astype(np.uint16)
    colors = cv2.addWeighted(colors, .82, np.full_like(colors, 105), .18, 0)
    pixels = (ink[:, :, :, :, None] * colors[:, :, None, None, :]) // 255
    return pixels.transpose(0, 2, 1, 3, 4).reshape(rows * cell_h, WIDTH, 3)[:HEIGHT].astype(np.uint8)



class AvatarScene:
    def __init__(self):
        rng = np.random.default_rng(815)
        cloud = cv2.resize(rng.uniform(8, 48, size=(15, 23)).astype(np.uint8),
                           (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC)
        background = _ascii_background(cv2.cvtColor(cloud, cv2.COLOR_GRAY2BGR))
        self.ascii_character = AsciiCharacter(background)
        self.head_renderer = HeadRenderer.load()
        self.video_background = VideoBackground(VIDEO_BACKGROUND)

    def close(self):
        self.video_background.close()
        self.head_renderer.close()

    def render(self, gaze_x, gaze_y, pose, expressions, pinch, shoulders, *,
               ripple, echo, time_seconds, rain, glitch, patterns, rain_params):
        pixels = self.head_renderer.render(gaze_x, gaze_y, pose, expressions, pinch,
                                           shoulders, time_seconds)
        video = self.video_background.frame(time_seconds)
        return self.ascii_character.render(pixels, ripple, echo, time_seconds, video,
                                           rain, glitch, patterns, rain_params)
