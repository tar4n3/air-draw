
import numpy as np
import cv2


class DrawCanvas:
    def __init__(self, width, height, line_color=(60, 220, 60), thickness=4):
        self.width = width
        self.height = height
        self.line_color = line_color
        self.thickness = thickness
        self.layer = np.zeros((height, width, 3), dtype=np.uint8)
        self._last_point = None

    def pen_down_at(self, point):
        """Start or continue a stroke at `point` (x, y)."""
        if self._last_point is not None:
            cv2.line(self.layer, self._last_point, point,
                      self.line_color, self.thickness, lineType=cv2.LINE_AA)
        self._last_point = point

    def pen_up(self):
        """Break the current stroke so the next pen_down starts fresh
        instead of connecting to wherever the pen last was."""
        self._last_point = None

    def erase_at(self, point, radius=40):
        """Rub out drawing under a circle at `point` (x, y) -- an eraser
        pass, not a full clear. Also breaks the current stroke, same as
        pen_up, so drawing doesn't resume mid-erase with a stray line."""
        cv2.circle(self.layer, point, radius, (0, 0, 0), -1)
        self._last_point = None

    def clear(self):
        self.layer[:] = 0
        self._last_point = None

    def composite_onto(self, frame):
        """Overlay the drawing on top of a video frame."""
        mask = self.layer.any(axis=2)
        out = frame.copy()
        out[mask] = self.layer[mask]
        return out

    def save_png(self, path, background=None):
        """Save the drawing. If `background` is given, composite onto it;
        otherwise save the drawing on a white background."""
        if background is not None:
            img = self.composite_onto(background)
        else:
            img = np.full((self.height, self.width, 3), 255, dtype=np.uint8)
            mask = self.layer.any(axis=2)
            img[mask] = self.layer[mask]
        cv2.imwrite(path, img)