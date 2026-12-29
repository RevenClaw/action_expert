"""A window that shows the simulation while a policy server controls it."""
import time

import cv2
import numpy as np

from sim.env import CONTROL_HZ

WINDOW = "action_expert"


class LiveView:
    """Left: side view. Right: the front and wrist images the model receives. Press q or close the window to stop.

    Steps are shown at real speed (20 per second). While the server works the picture freezes and shows the time waited.
    """

    def __init__(self, title="", speed=1.0):
        self.title, self.period = title, 1.0 / (CONTROL_HZ * speed)
        self.stopped, self._frame, self._next = False, None, 0.0
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)

    def _draw(self, frame, status, color):
        bar = np.full((36, frame.shape[1], 3), 30, np.uint8)
        cv2.putText(bar, f"{self.title}   {status}   (q = stop)", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
        cv2.imshow(WINDOW, np.vstack([bar, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)]))

    def _pump(self, ms):
        """Let the window handle events; notice q or a closed window."""
        if cv2.waitKey(max(1, int(ms))) & 0xFF == ord("q") or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            self.stopped = True

    def show(self, frame, step):
        self._frame = frame
        self._draw(frame, f"step {step}: moving", (120, 230, 120))
        now = time.perf_counter()
        self._next = max(self._next + self.period, now)  # after a wait, continue from now instead of rushing to catch up
        self._pump((self._next - now) * 1000)

    def waiting(self, frame, ms):
        """Called repeatedly while a request is out."""
        self._draw(frame if self._frame is None else self._frame, f"waiting for the model: {ms:4.0f} ms", (80, 190, 255))
        self._pump(10)

    def new_trial(self, title):
        self.title, self._frame = title, None

    def hold(self, status, seconds=1.5):
        """Keep the last picture up with a result."""
        end = time.perf_counter() + seconds
        while self._frame is not None and not self.stopped and time.perf_counter() < end:
            self._draw(self._frame, status, (255, 255, 255))
            self._pump(20)

    def close(self):
        cv2.destroyAllWindows()
