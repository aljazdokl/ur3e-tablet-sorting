"""Clean camera abstraction built for DroidCam Client ('DroidCam Video') on Windows.

Why PyAV DirectShow by name?
  - OpenCV 5.1's CAP_DSHOW throws a C++ exception on 'DroidCam Video', and numeric
    indices (0, 1, 2) can shift or accidentally open the laptop webcam / Iriun.
  - PyAV opens 'video=DroidCam Video' directly by exact Windows DirectShow device
    name, so DroidCam Client stays running (letting you adjust manual focus live).

Supported `--source` values:
  - "DroidCam Video" (default) : DroidCam PC Client virtual camera via DirectShow
  - Any other DirectShow camera name (e.g. "Integrated Camera")
  - "usb-http"                 : Direct USB ADB stream (http://127.0.0.1:4747/video)
                                 when DroidCam PC Client is closed
  - "http://<ip>:4747/video"   : Direct Wi-Fi stream
  - "0", "1", ...              : Standard OpenCV webcam index
"""

from __future__ import annotations

import shutil
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

import av
import cv2
import numpy as np

DEFAULT_SOURCE = "DroidCam Video"
DEFAULT_DROIDCAM_CONTROL_URL = "http://127.0.0.1:4747"


def toggle_droidcam_flash(control_url: str = DEFAULT_DROIDCAM_CONTROL_URL) -> bool:
    """Toggle the phone's LED flash/torch via DroidCam's local USB/Wi-Fi HTTP API.

    Returns True if the command succeeded, False otherwise.
    """
    url = control_url.rstrip("/") + "/v1/camera/torch_toggle"
    req = urllib.request.Request(url, method="PUT")
    try:
        with urllib.request.urlopen(req, timeout=2) as resp:
            return 200 <= resp.status < 300
    except urllib.error.HTTPError as exc:
        print(f"[Flash] DroidCam returned HTTP {exc.code}: {exc.reason}")
        return False
    except Exception as exc:
        print(f"[Flash] Could not reach DroidCam at {url}: {exc}")
        return False

_ROTATE_CODES = {
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}

_DROIDCAM_ADB_PATHS = [
    Path(r"C:\Program Files\DroidCam\Client\data\obs-plugins\droidcam-obs\adb\adb.exe"),
    Path(r"C:\Program Files (x86)\DroidCam\adb\adb.exe"),
]


_SHOWN_WINDOWS: dict[str, tuple[int, int]] = {}


def show_fitted(window_name: str, img: np.ndarray, max_w: int = 1280, max_h: int = 820) -> None:
    """Display an image in a resizable window sized to fit comfortably on a 1080p screen.

    Full native resolution is still used for calibration/detection; only the display window is scaled.
    """
    h, w = img.shape[:2]
    if _SHOWN_WINDOWS.get(window_name) != (w, h):
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        scale = min(max_w / w, max_h / h, 1.0)
        cv2.resizeWindow(window_name, max(1, int(w * scale)), max(1, int(h * scale)))
        _SHOWN_WINDOWS[window_name] = (w, h)
    cv2.imshow(window_name, img)


def hud_scale(frame: np.ndarray) -> tuple[float, int]:
    """Return readable OpenCV font scale and thickness proportional to frame height."""
    s = max(0.6, frame.shape[0] / 720.0 * 0.65)
    t = max(2, int(round(frame.shape[0] / 720.0 * 2)))
    return s, t


def rotate_frame(frame: np.ndarray, rotate_deg: int = 0) -> np.ndarray:
    """Rotate a BGR frame clockwise by 0, 90, 180, or 270 degrees."""
    code = _ROTATE_CODES.get(rotate_deg % 360)
    return cv2.rotate(frame, code) if code is not None else frame


def compute_focus_score(frame: np.ndarray) -> float:
    """Laplacian variance sharpness metric (higher = sharper manual focus)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def is_green_driver_frame(frame: np.ndarray) -> bool:
    """True when DroidCam Video outputs an all-zero YUV frame (solid green BGR ~ [0, 135/77, 0])."""
    if frame.ndim != 3 or frame.shape[2] != 3:
        return False
    b, g, r = frame.mean(axis=(0, 1))
    b_std, g_std, r_std = frame.std(axis=(0, 1))
    return (b_std < 1.0 and g_std < 1.0 and r_std < 1.0) and b < 3.0 and r < 3.0 and 60.0 <= g <= 150.0


def _ensure_adb_forward(port: int = 4747) -> None:
    adb = shutil.which("adb")
    if adb is None:
        for candidate in _DROIDCAM_ADB_PATHS:
            if candidate.exists():
                adb = str(candidate)
                break
    if adb:
        subprocess.run(
            [adb, "forward", f"tcp:{port}", f"tcp:{port}"],
            capture_output=True,
            timeout=5,
            check=False,
        )


class CameraStream:
    """Unified camera reader supporting DroidCam Video (DirectShow by name), HTTP, or OpenCV index."""

    def __init__(self, source: str = DEFAULT_SOURCE, rotate_deg: int = 0) -> None:
        self.source = source.strip()
        self.rotate_deg = rotate_deg % 360
        self._av_container: av.container.InputContainer | None = None
        self._av_frames = None
        self._cv_cap: cv2.VideoCapture | None = None
        self._open()

    def _open(self) -> None:
        src = self.source

        # Mode 1: Direct USB HTTP stream (when DroidCam PC Client is closed)
        if src.lower() == "usb-http":
            _ensure_adb_forward(4747)
            src = "http://127.0.0.1:4747/video"

        # Mode 2: HTTP / RTSP stream
        if src.startswith(("http://", "https://", "rtsp://")):
            cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not cap.isOpened():
                raise RuntimeError(
                    f"Could not open stream '{src}'. "
                    "If using DroidCam USB HTTP, close DroidCam PC Client first (otherwise it reports Busy)."
                )
            self._cv_cap = cap
            print(f"[Camera] Opened network stream: {src}")
            return

        # Mode 3: Numeric OpenCV webcam index
        if src.isdigit():
            idx = int(src)
            for backend_name, backend in [("DSHOW", cv2.CAP_DSHOW), ("MSMF", cv2.CAP_MSMF), ("AUTO", cv2.CAP_ANY)]:
                cap = cv2.VideoCapture(idx, backend)
                if cap.isOpened():
                    ret, frame = cap.read()
                    if ret and frame is not None and frame.size > 0:
                        self._cv_cap = cap
                        h, w = frame.shape[:2]
                        print(f"[Camera] Opened index {idx} ({w}x{h}, backend={backend_name})")
                        return
                cap.release()
            raise RuntimeError(f"Could not open webcam index {idx}.")

        # Mode 4: DirectShow device by exact name (default: "DroidCam Video")
        dshow_target = src if src.startswith("video=") else f"video={src}"
        try:
            self._av_container = av.open(
                dshow_target,
                format="dshow",
                options={"rtbufsize": "50M"},
            )
            self._av_frames = self._av_container.decode(video=0)
            stream = self._av_container.streams.video[0]
            print(f"[Camera] Opened DirectShow device '{src}' ({stream.width}x{stream.height})")
        except Exception as exc:
            raise RuntimeError(
                f"Could not open DirectShow device '{src}'.\n"
                "Make sure DroidCam Client is installed and running.\n"
                f"Underlying error: {exc}"
            ) from exc

    def read(self) -> tuple[bool, np.ndarray | None]:
        """Grab the next BGR frame."""
        if self._av_frames is not None:
            try:
                av_frame = next(self._av_frames)
                frame = av_frame.to_ndarray(format="bgr24")
            except StopIteration:
                return False, None
            except Exception:
                return False, None
        elif self._cv_cap is not None:
            ok, frame = self._cv_cap.read()
            if not ok or frame is None:
                return False, None
        else:
            return False, None

        if self.rotate_deg:
            frame = rotate_frame(frame, self.rotate_deg)
        return True, frame

    def close(self) -> None:
        if self._av_container is not None:
            try:
                self._av_container.close()
            except Exception:
                pass
            self._av_container = None
            self._av_frames = None
        if self._cv_cap is not None:
            self._cv_cap.release()
            self._cv_cap = None

    def __enter__(self) -> CameraStream:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
