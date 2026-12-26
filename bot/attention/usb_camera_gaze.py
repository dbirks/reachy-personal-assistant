"""Lightweight USB-camera gaze provider (no GStreamer, no frame persistence).

Reachy Mini's USB camera is exposed directly as V4L2 (e.g. ``/dev/video2``)
and can be polled at low FPS with OpenCV plus a bundled Haar cascade.  This
provider keeps a tiny CPU footprint: frames are downscaled to <= 320 px wide,
processed by a single daemon thread, and are never written to disk.  Every
failure mode degrades to "no face" instead of raising.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Callable

from .gaze_source import GazeReading


def discover_reachy_camera_device(
    v4l_dir: Path | str = "/sys/class/video4linux",
) -> str | None:
    """Return ``/dev/videoN`` for the first Reachy camera device, or None.

    Scans sorted ``video*`` entries under ``v4l_dir`` and reads each entry's
    ``name`` file.  The first entry whose name contains "reachy" *and*
    "camera" (case-insensitive) wins; otherwise the first entry containing
    "reachy" is returned as a fallback.  Missing/unreadable directories and
    no-match cases return ``None``.
    """
    root = Path(v4l_dir)
    if not root.is_dir():
        return None
    try:
        entries = sorted(root.iterdir(), key=lambda entry: entry.name)
    except OSError:
        return None
    fallback: str | None = None
    for entry in entries:
        if not entry.name.startswith("video"):
            continue
        try:
            name = (entry / "name").read_text(errors="replace").strip().lower()
        except OSError:
            continue
        if "reachy" not in name:
            continue
        if "camera" in name:
            return f"/dev/{entry.name}"
        if fallback is None:
            fallback = f"/dev/{entry.name}"
    return fallback


class UsbCameraGazeProvider:
    """Low-FPS :class:`~attention.gaze_source.GazeProvider` from a USB webcam.

    Implements the ``GazeProvider`` protocol (``current_gaze() ->
    GazeReading``) on top of plain V4L2 via OpenCV.  ``start()`` spawns one
    daemon thread that polls ``poll_hz`` frames per second; ``current_gaze()``
    is a non-blocking O(1) read of the latest result and expires stale faces
    after ``stale_after_s`` seconds.
    """

    #: Frames are downscaled to this width (or less) before detection.
    MAX_WIDTH = 320

    def __init__(
        self,
        device: str | int | None = None,
        *,
        poll_hz: float = 3.0,
        max_offset: float = 0.45,
        min_face_ratio: float = 0.08,
        stale_after_s: float = 1.5,
        capture_factory: Callable[[Any], Any] | None = None,
        detector: Any | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.device = device
        self.poll_hz = max(float(poll_hz), 0.1)
        self.max_offset = float(max_offset)
        self.min_face_ratio = float(min_face_ratio)
        self.stale_after_s = float(stale_after_s)
        self._capture_factory = capture_factory
        self._detector = detector
        self._clock = clock
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._capture: Any | None = None
        self._last_reading = GazeReading()
        self._running = False

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> bool:
        """Open the camera and start polling.  Idempotent; never raises."""
        if self._running:
            return True
        device = self.device
        if device is None:
            device = discover_reachy_camera_device()
        if device is None:
            return False
        capture = None
        try:
            capture = self._open_capture(device)
            if capture is None:
                return False
            if self._detector is None and not self._load_detector():
                capture.release()
                return False
            self._capture = capture
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._poll_loop, name="usb-camera-gaze", daemon=True
            )
            self._thread.start()
            self._running = True
            return True
        except Exception:
            if capture is not None:
                try:
                    capture.release()
                except Exception:
                    pass
            return False

    def _open_capture(self, device: str | int) -> Any | None:
        if self._capture_factory is not None:
            capture = self._capture_factory(device)
        else:
            import cv2

            capture = cv2.VideoCapture(device, cv2.CAP_V4L2)
            if not capture.isOpened():
                try:
                    capture.release()
                except Exception:
                    pass
                capture = cv2.VideoCapture(device)
        if capture is None or not capture.isOpened():
            if capture is not None:
                try:
                    capture.release()
                except Exception:
                    pass
            return None
        return capture

    def _load_detector(self) -> bool:
        try:
            import cv2

            cascade_path = (
                str(cv2.data.haarcascades) + "haarcascade_frontalface_default.xml"
            )
            detector = cv2.CascadeClassifier(cascade_path)
            if detector.empty():
                return False
            self._detector = detector
            return True
        except Exception:
            return False

    def _poll_loop(self) -> None:
        interval = 1.0 / self.poll_hz
        while not self._stop_event.is_set():
            try:
                self.poll_once()
            except Exception:
                pass  # degrade silently; staleness handles any gap
            self._stop_event.wait(interval)

    def close(self) -> None:
        """Stop the poll thread, release the capture, and clear state."""
        self._stop_event.set()
        thread = self._thread
        self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.0)
        capture = self._capture
        self._capture = None
        if capture is not None:
            try:
                capture.release()
            except Exception:
                pass
        with self._lock:
            self._last_reading = GazeReading()
        self._running = False

    def __enter__(self) -> "UsbCameraGazeProvider":
        self.start()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    # -- sampling ----------------------------------------------------------

    def poll_once(self) -> GazeReading:
        """Read and analyse one frame synchronously.  Never persists frames."""
        now = self._clock()
        reading = GazeReading(timestamp=now)
        capture = self._capture
        if capture is not None and self._detector is not None:
            try:
                ok, frame = capture.read()
            except Exception:
                ok, frame = False, None
            if ok and frame is not None:
                reading = self._analyze(frame, now)
        with self._lock:
            self._last_reading = reading
        return reading

    def _analyze(self, frame: Any, now: float) -> GazeReading:
        import cv2

        gray = frame
        if getattr(gray, "ndim", 2) == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
        height, width = gray.shape[:2]
        if width > self.MAX_WIDTH:
            new_width = self.MAX_WIDTH
            new_height = max(1, int(round(height * new_width / width)))
            gray = cv2.resize(
                gray, (new_width, new_height), interpolation=cv2.INTER_AREA
            )
            height, width = gray.shape[:2]
        if width <= 0 or height <= 0:
            return GazeReading(timestamp=now)
        faces = self._detector.detectMultiScale(
            gray, scaleFactor=1.2, minNeighbors=5, minSize=(24, 24)
        )
        if faces is None or len(faces) == 0:
            return GazeReading(timestamp=now)
        largest = max(faces, key=lambda face: face[2] * face[3])
        fx, fy, fw, fh = (float(value) for value in largest[:4])
        x = ((fx + fw / 2.0) / width) * 2.0 - 1.0
        y = ((fy + fh / 2.0) / height) * 2.0 - 1.0
        face_ratio = fw / width
        looking = (
            abs(x) <= self.max_offset
            and abs(y) <= self.max_offset
            and face_ratio >= self.min_face_ratio
        )
        return GazeReading(True, looking, x, y, now)

    def current_gaze(self) -> GazeReading:
        """Thread-safe, non-blocking latest reading with staleness expiry."""
        with self._lock:
            reading = self._last_reading
        if (
            reading.face_detected
            and self._clock() - reading.timestamp > self.stale_after_s
        ):
            return GazeReading()
        return reading