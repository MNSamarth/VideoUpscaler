"""Zero-temp-file rawvideo FFmpeg decoder and encoder pipes."""

from __future__ import annotations

import subprocess
import threading
from pathlib import Path
from typing import Iterator

import numpy as np


def _drain_stderr(stream, sink: list[str]) -> None:
    try:
        for line in iter(stream.readline, b""):
            sink.append(line.decode("utf-8", errors="replace"))
    finally:
        stream.close()


class FFmpegDecoder:
    """Streams raw RGB24 frames directly from FFmpeg stdout."""

    def __init__(
        self,
        input_path: str | Path,
        width: int,
        height: int,
        ffmpeg_bin: str = "ffmpeg",
    ) -> None:
        self.input_path = Path(input_path)
        self.width = width
        self.height = height
        self.frame_bytes = width * height * 3
        self.ffmpeg_bin = ffmpeg_bin
        self._proc: subprocess.Popen[bytes] | None = None
        self._stderr_lines: list[str] = []
        self._stderr_thread: threading.Thread | None = None

    def __enter__(self) -> FFmpegDecoder:
        cmd = [
            self.ffmpeg_bin,
            "-v",
            "error",
            "-i",
            str(self.input_path),
            "-map",
            "0:v:0",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=self.frame_bytes * 2,
        )
        assert self._proc.stderr is not None
        self._stderr_thread = threading.Thread(
            target=_drain_stderr,
            args=(self._proc.stderr, self._stderr_lines),
            daemon=True,
        )
        self._stderr_thread.start()
        return self

    def frames(self) -> Iterator[np.ndarray]:
        if self._proc is None or self._proc.stdout is None:
            raise RuntimeError("Decoder is not open")

        stdout = self._proc.stdout
        while True:
            raw = stdout.read(self.frame_bytes)
            if not raw:
                break
            if len(raw) < self.frame_bytes:
                raise RuntimeError(
                    f"Incomplete frame from FFmpeg decoder: expected {self.frame_bytes} bytes, got {len(raw)}"
                )
            yield np.frombuffer(bytearray(raw), dtype=np.uint8).reshape(
                (self.height, self.width, 3)
            )

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._proc is None:
            return
        if self._proc.stdout is not None:
            self._proc.stdout.close()
        if exc_type is not None and self._proc.poll() is None:
            self._proc.terminate()
        rc = self._proc.wait()
        if self._stderr_thread is not None:
            self._stderr_thread.join(timeout=2.0)
        if exc_type is None and rc != 0:
            err = "".join(self._stderr_lines).strip()
            raise RuntimeError(f"FFmpeg decoder exited with code {rc}: {err}")


class FFmpegEncoder:
    """Pipes raw RGB24 frames to FFmpeg H.264 encoder while stream-copying original audio."""

    def __init__(
        self,
        source_input_path: str | Path,
        output_path: str | Path,
        width: int,
        height: int,
        r_frame_rate: str,
        has_audio: bool = True,
        crf: int = 16,
        preset: str = "slow",
        ffmpeg_bin: str = "ffmpeg",
    ) -> None:
        self.source_input_path = Path(source_input_path)
        self.output_path = Path(output_path)
        self.width = width
        self.height = height
        self.r_frame_rate = r_frame_rate
        self.has_audio = has_audio
        self.crf = crf
        self.preset = preset
        self.ffmpeg_bin = ffmpeg_bin
        self._proc: subprocess.Popen[bytes] | None = None
        self._stderr_lines: list[str] = []
        self._stderr_thread: threading.Thread | None = None

    def __enter__(self) -> FFmpegEncoder:
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            self.ffmpeg_bin,
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{self.width}x{self.height}",
            "-r",
            self.r_frame_rate,
            "-i",
            "pipe:0",
            "-i",
            str(self.source_input_path),
            "-map",
            "0:v:0",
        ]
        if self.has_audio:
            cmd.extend(["-map", "1:a?", "-c:a", "copy"])

        cmd.extend(
            [
                "-c:v",
                "libx264",
                "-crf",
                str(self.crf),
                "-preset",
                self.preset,
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(self.output_path),
            ]
        )
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=self.width * self.height * 3 * 2,
        )
        assert self._proc.stderr is not None
        self._stderr_thread = threading.Thread(
            target=_drain_stderr,
            args=(self._proc.stderr, self._stderr_lines),
            daemon=True,
        )
        self._stderr_thread.start()
        return self

    def write_frame(self, frame_bytes: bytes) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise RuntimeError("Encoder is not open")
        self._proc.stdin.write(frame_bytes)

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._proc is None:
            return
        if self._proc.stdin is not None:
            try:
                self._proc.stdin.close()
            except BrokenPipeError:
                pass
        if exc_type is not None and self._proc.poll() is None:
            self._proc.terminate()
        rc = self._proc.wait()
        if self._stderr_thread is not None:
            self._stderr_thread.join(timeout=2.0)
        if exc_type is None and rc != 0:
            err = "".join(self._stderr_lines).strip()
            raise RuntimeError(f"FFmpeg encoder exited with code {rc}: {err}")
