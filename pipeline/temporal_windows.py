"""Scene-bounded temporal windows for timestamped video frames."""

from fractions import Fraction
from typing import Callable, Iterator

import cv2
import numpy as np


TimedFrame = tuple[np.ndarray, Fraction]
WindowProcessor = Callable[[list[np.ndarray], range], list[np.ndarray]]


class TemporalWindows:
    """Carry context between windows and emit each source timestamp once."""

    def __init__(self, process: WindowProcessor, window: int, context: int) -> None:
        if window < 1 or context < 0:
            raise ValueError("Temporal window must be positive and context nonnegative")
        self.process = process
        self.window = window
        self.context = context
        self.frames: list[TimedFrame] = []
        self.left_context = 0
        self.last_thumb: np.ndarray | None = None

    def _emit(self, count: int) -> Iterator[TimedFrame]:
        end = self.left_context + count
        batch = self.frames[:end + self.context]
        keep = range(self.left_context, end)
        output = self.process([rgb for rgb, _ in batch], keep)
        if len(output) != count:
            raise RuntimeError("Sequence model returned the wrong frame count")

        retained = min(end, self.context)
        self.frames = self.frames[end - retained:]
        self.left_context = retained
        for restored, index in zip(output, keep):
            yield restored, batch[index][1]

    def push(self, frame: np.ndarray, timestamp: Fraction) -> Iterator[TimedFrame]:
        thumbnail = cv2.resize(frame, (48, 27), interpolation=cv2.INTER_AREA)
        if self.last_thumb is not None:
            difference = cv2.absdiff(thumbnail, self.last_thumb)
            if difference.mean() > 36 or (self.frames and timestamp - self.frames[-1][1] > Fraction(1, 3)):
                yield from self.finish()
        self.last_thumb = thumbnail
        self.frames.append((frame, timestamp))
        if len(self.frames) - self.left_context >= self.window + self.context:
            yield from self._emit(self.window)

    def finish(self) -> Iterator[TimedFrame]:
        while len(self.frames) > self.left_context:
            count = min(self.window, len(self.frames) - self.left_context)
            yield from self._emit(count)
        self.frames.clear()
        self.left_context = 0
        self.last_thumb = None
