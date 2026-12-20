"""Low-latency camera abstraction built for DroidCam Client ('DroidCam Video') on Windows.

Key design choices for smooth, zero-delay 2560x1440 streaming:
  - Background grabber thread continuously drains incoming frames and keeps ONLY
    the newest frame, preventing multi-second DirectShow buffer lag.
  - PyAV opens 'video=DroidCam Video' directly by exact Windows DirectShow device
    name, avoiding OpenCV 5.1 CAP_DSHOW crashes and numeric index confusion.
  - Precomputed undistortion remap maps (cv2.initUndistortRectifyMap + cv2.remap)
    run ~5-10x faster than cv2.undistort() on high-resolution frames.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import av
import cv2
import numpy as np

DEFAULT_SOURCE = "DroidCam Video"
DEFAULT_DROIDCAM_CONTROL_URL = "http://127.0.0.1:4747"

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


def _find_adb() -> str | None:
    adb = shutil.which("adb")
    if adb:
        return adb
    for candidate in _DROIDCAM_ADB_PATHS:
        if candidate.exists():
            return str(candidate)
    return None


def resolve_droidcam_control_url(control_url: str = DEFAULT_DROIDCAM_CONTROL_URL) -> str:
    """Resolve the active DroidCam USB control URL.

    DroidCam Client sometimes shifts its ADB port forward (e.g. 4747 -> 4748) after
    reconnects. When using the default localhost URL, query `adb forward --list` to
    find the active local port mapped to phone port 4747.
    """
    if control_url.rstrip("/") != DEFAULT_DROIDCAM_CONTROL_URL:
        return control_url.rstrip("/")

    adb = _find_adb()
    if adb:
        try:
            proc = subprocess.run(
                [adb, "forward", "--list"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            matches = re.findall(r"tcp:(\d+)\s+tcp:4747\b", proc.stdout or "")
            # Prefer the most recently added mapping (usually last line)
            for local_port in reversed(matches):
                candidate = f"http://127.0.0.1:{local_port}"
                try:
                    with urllib.request.urlopen(candidate + "/", timeout=1) as resp:
                        if 200 <= resp.status < 400:
                            return candidate
                except Exception:
                    continue
        except Exception:
            pass

    return DEFAULT_DROIDCAM_CONTROL_URL


def toggle_droidcam_flash(control_url: str = DEFAULT_DROIDCAM_CONTROL_URL) -> bool:
    """Toggle the phone's LED flash/torch via DroidCam's local USB/Wi-Fi HTTP API."""
    base_url = resolve_droidcam_control_url(control_url)
    url = base_url.rstrip("/") + "/v1/camera/torch_toggle"
    req = urllib.request.Request(url, method="PUT")
    try:
        with urllib.request.urlopen(req, timeout=2) as resp:
            return 200 <= resp.status < 300
    except urllib.error.HTTPError as exc:
        print(f"[Flash] DroidCam returned HTTP {exc.code}: {exc.reason} ({url})")
        return False
    except Exception as exc:
        print(f"[Flash] Could not reach DroidCam at {url}: {exc}")
        return False


def show_fitted(window_name: str, img: np.ndarray, max_w: int = 1280, max_h: int = 820) -> None:
    """Display an image resized to fit a 1080p screen while keeping full-res processing."""
    h, w = img.shape[:2]
    scale = min(max_w / w, max_h / h, 1.0)
    disp_w, disp_h = max(1, int(w * scale)), max(1, int(h * scale))

    disp = cv2.resize(img, (disp_w, disp_h), interpolation=cv2.INTER_LINEAR) if scale < 1.0 else img

    if _SHOWN_WINDOWS.get(window_name) != (disp_w, disp_h):
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, disp_w, disp_h)
        _SHOWN_WINDOWS[window_name] = (disp_w, disp_h)
    cv2.imshow(window_name, disp)


def hud_scale(frame: np.ndarray) -> tuple[float, int]:
    """Return readable OpenCV font scale and thickness proportional to frame height."""
    s = max(0.6, frame.shape[0] / 720.0 * 0.65)
    t = max(2, int(round(frame.shape[0] / 720.0 * 2)))
    return s, t


def rotate_frame(frame: np.ndarray, rotate_deg: int = 0) -> np.ndarray:
    """Rotate a BGR frame clockwise by 0, 90, 180, or 270 degrees."""
    code = _ROTATE_CODES.get(rotate_deg % 360)
    return cv2.rotate(frame, code) if code is not None else frame


@dataclass
class CameraMetrics:
    focus_score: float
    bg_luma: float           # 20th percentile brightness inside ROI (black A4 paper)
    hi_luma: float           # 99th percentile brightness inside ROI (white pills/squares)
    contrast: float          # hi_luma - bg_luma
    clipped_pct: float       # % of pixels >= 252 inside ROI (overexposure / blooming)
    ev_status: str           # "OK", "OVEREXPOSED", "BG TOO BRIGHT", "TOO DARK", "LOW CONTRAST"
    wb_rgb: tuple[float, float, float] | None  # mean (R, G, B) of bright neutral pixels inside ROI
    wb_status: str           # "OK", "TOO WARM (R>B)", "TOO COOL (B>R)", "NO WHITE IN ROI"
    roi_box: tuple[int, int, int, int]  # (x0, y0, x1, y1)


def compute_roi_box(frame_shape: tuple[int, ...], roi_frac: float = 0.5) -> tuple[int, int, int, int]:
    """Return a centered (x0, y0, x1, y1) box covering `roi_frac` of width and height."""
    h, w = frame_shape[:2]
    frac = max(0.15, min(1.0, roi_frac))
    rw, rh = int(w * frac), int(h * frac)
    x0 = (w - rw) // 2
    y0 = (h - rh) // 2
    return x0, y0, x0 + rw, y0 + rh


def analyze_camera_setup(frame: np.ndarray, roi_frac: float = 0.5) -> CameraMetrics:
    """Measure MF (sharpness), EV (black BG / white peak / clipping), and WB (RGB balance) inside a centered ROI.

    Measuring only inside the centered ROI ignores surrounding table/chair clutter outside the black A4 paper.
    """
    x0, y0, x1, y1 = compute_roi_box(frame.shape, roi_frac)
    roi = frame[y0:y1, x0:x1]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi

    focus = compute_focus_score(gray)

    # Subsample ROI slightly for fast percentile calculation on 1440p frames
    gray_small = gray[::2, ::2]
    bg_luma = float(np.percentile(gray_small, 20))
    hi_luma = float(np.percentile(gray_small, 99.0))
    contrast = hi_luma - bg_luma
    clipped_pct = float(np.mean(gray_small >= 252) * 100.0)

    if clipped_pct > 1.0:
        ev_status = "OVEREXPOSED (lower EV)"
    elif bg_luma > 85.0:
        ev_status = "BG TOO BRIGHT (lower EV)"
    elif hi_luma < 130.0:
        ev_status = "TOO DARK (raise EV / flash)"
    elif contrast < 80.0:
        ev_status = "LOW CONTRAST"
    else:
        ev_status = "OK"

    # White balance check on bright non-clipped pixels (white pills or checkerboard squares) inside ROI
    wb_rgb: tuple[float, float, float] | None = None
    wb_status = "NO WHITE IN ROI"
    if roi.ndim == 3:
        roi_small = roi[::2, ::2]
        white_mask = (gray_small >= max(135.0, float(np.percentile(gray_small, 95)))) & (gray_small < 250)
        if int(np.count_nonzero(white_mask)) >= 50:
            bgr_vals = roi_small[white_mask]
            mean_b, mean_g, mean_r = bgr_vals.mean(axis=0)
            wb_rgb = (float(mean_r), float(mean_g), float(mean_b))
            avg = (mean_r + mean_g + mean_b) / 3.0
            if avg > 1.0:
                rb_diff = (mean_r - mean_b) / avg
                max_dev = max(abs(mean_r - avg), abs(mean_g - avg), abs(mean_b - avg)) / avg
                if max_dev <= 0.10:
                    wb_status = "OK"
                elif rb_diff > 0.08:
                    wb_status = "TOO WARM (lower K)"
                elif rb_diff < -0.08:
                    wb_status = "TOO COOL (raise K)"
                else:
                    wb_status = "SLIGHT TINT"

    return CameraMetrics(
        focus_score=focus,
        bg_luma=bg_luma,
        hi_luma=hi_luma,
        contrast=contrast,
        clipped_pct=clipped_pct,
        ev_status=ev_status,
        wb_rgb=wb_rgb,
        wb_status=wb_status,
        roi_box=(x0, y0, x1, y1),
    )


def compute_focus_score(frame: np.ndarray, max_width: int = 960) -> float:
    """Fast Laplacian variance sharpness metric (higher = sharper manual focus)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    h, w = gray.shape[:2]
    if w > max_width:
        scale = max_width / w
        gray = cv2.resize(gray, (max_width, int(h * scale)), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def is_green_driver_frame(frame: np.ndarray) -> bool:
    """True when DroidCam Video outputs an all-zero YUV frame (solid green BGR ~ [0, 135/77, 0])."""
    if frame.ndim != 3 or frame.shape[2] != 3:
        return False
    # Subsample for instant check on 1440p+ frames
    sample = frame[::16, ::16]
    b, g, r = sample.mean(axis=(0, 1))
    b_std, g_std, r_std = sample.std(axis=(0, 1))
    return (b_std < 1.0 and g_std < 1.0 and r_std < 1.0) and b < 3.0 and r < 3.0 and 60.0 <= g <= 150.0


class FastUndistorter:
    """Caches cv2.initUndistortRectifyMap per frame size for 5-10x faster undistortion."""

    def __init__(self, camera_matrix: np.ndarray | None, dist_coeffs: np.ndarray | None) -> None:
        self.camera_matrix = camera_matrix
        self.dist_coeffs = dist_coeffs
        self._size: tuple[int, int] | None = None
        self._map1: np.ndarray | None = None
        self._map2: np.ndarray | None = None

    def update(self, camera_matrix: np.ndarray, dist_coeffs: np.ndarray) -> None:
        self.camera_matrix = camera_matrix
        self.dist_coeffs = dist_coeffs
        self._size = None

    def apply(self, frame: np.ndarray) -> np.ndarray:
        if self.camera_matrix is None or self.dist_coeffs is None:
            return frame
        h, w = frame.shape[:2]
        if self._size != (w, h):
            self._map1, self._map2 = cv2.initUndistortRectifyMap(
                self.camera_matrix, self.dist_coeffs, None, self.camera_matrix, (w, h), cv2.CV_16SC2
            )
            self._size = (w, h)
        return cv2.remap(frame, self._map1, self._map2, cv2.INTER_LINEAR)


def _ensure_adb_forward(port: int = 4747) -> None:
    adb = _find_adb()
    if adb:
        subprocess.run(
            [adb, "forward", f"tcp:{port}", f"tcp:{port}"],
            capture_output=True,
            timeout=5,
            check=False,
        )


class CameraStream:
    """Low-latency threaded camera reader that always returns the latest frame (drops stale frames)."""

    def __init__(self, source: str = DEFAULT_SOURCE, rotate_deg: int = 0) -> None:
        self.source = source.strip()
        self.rotate_deg = rotate_deg % 360
        self._av_container: av.container.InputContainer | None = None
        self._av_frames = None
        self._cv_cap: cv2.VideoCapture | None = None

        self._lock = threading.Lock()
        self._new_frame_event = threading.Event()
        self._stop_event = threading.Event()
        self._latest_frame: np.ndarray | None = None
        self._ended = False
        self._thread: threading.Thread | None = None

        self._open()
        self._start_grabber()

    def _open(self) -> None:
        src = self.source

        if src.lower() == "usb-http":
            _ensure_adb_forward(4747)
            src = "http://127.0.0.1:4747/video"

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

        dshow_target = src if src.startswith("video=") else f"video={src}"
        try:
            self._av_container = av.open(
                dshow_target,
                format="dshow",
                options={
                    "rtbufsize": "16M",
                    "fflags": "nobuffer",
                    "flags": "low_delay",
                },
            )
            self._av_frames = self._av_container.decode(video=0)
            stream = self._av_container.streams.video[0]
            print(f"[Camera] Opened DirectShow device '{src}' ({stream.width}x{stream.height}, low-latency thread)")
        except Exception as exc:
            raise RuntimeError(
                f"Could not open DirectShow device '{src}'.\n"
                "Make sure DroidCam Client is installed and running.\n"
                f"Underlying error: {exc}"
            ) from exc

    def _grab_raw(self) -> tuple[bool, np.ndarray | None]:
        if self._av_frames is not None:
            try:
                av_frame = next(self._av_frames)
                return True, av_frame.to_ndarray(format="bgr24")
            except Exception:
                return False, None
        if self._cv_cap is not None:
            ok, frame = self._cv_cap.read()
            return (True, frame) if (ok and frame is not None) else (False, None)
        return False, None

    def _grabber_loop(self) -> None:
        while not self._stop_event.is_set():
            ok, frame = self._grab_raw()
            if not ok or frame is None:
                with self._lock:
                    self._ended = True
                self._new_frame_event.set()
                break
            with self._lock:
                self._latest_frame = frame
            self._new_frame_event.set()

    def _start_grabber(self) -> None:
        self._thread = threading.Thread(target=self._grabber_loop, daemon=True)
        self._thread.start()

    def read(self, timeout: float = 2.0) -> tuple[bool, np.ndarray | None]:
        """Return the single newest BGR frame (dropping any older buffered frames)."""
        if not self._new_frame_event.wait(timeout=timeout):
            return False, None
        self._new_frame_event.clear()

        with self._lock:
            if self._ended and self._latest_frame is None:
                return False, None
            frame = self._latest_frame
            self._latest_frame = None

        if frame is None:
            return False, None
        if self.rotate_deg:
            frame = rotate_frame(frame, self.rotate_deg)
        return True, frame

    def close(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None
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
