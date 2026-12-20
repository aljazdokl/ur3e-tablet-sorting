"""Unified camera source helper for DroidCam (USB ADB tunnel, Wi-Fi URL, or webcam index).

Recommended for DroidCam over USB on Windows:
  Use `--camera usb` (connects directly via ADB port forwarding to http://127.0.0.1:4747/video).
  Note: Close or click Stop in DroidCam PC Client first, because the DroidCam phone app
  only serves one video client at a time (otherwise it replies "DroidCam is Busy").

Also supports:
  - DroidCam Wi-Fi stream: e.g. "http://192.168.1.50:4747/video" or "192.168.1.50"
  - Local webcam index: e.g. "0", "1"
  - Optional 90/180/270 degree frame rotation
"""

from __future__ import annotations

import re
import shutil
import subprocess
import urllib.request
from pathlib import Path

import cv2
import numpy as np

_BACKENDS: list[tuple[str, int]] = [
    ("DSHOW", cv2.CAP_DSHOW),
    ("MSMF", cv2.CAP_MSMF),
    ("AUTO", cv2.CAP_ANY),
]

_ROTATE_CODES = {
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}

_DROIDCAM_ADB_CANDIDATES = [
    Path(r"C:\Program Files\DroidCam\Client\data\obs-plugins\droidcam-obs\adb\adb.exe"),
    Path(r"C:\Program Files (x86)\DroidCam\adb\adb.exe"),
]


def _find_adb() -> str | None:
    """Locate adb.exe either on PATH or inside the DroidCam installation folder."""
    adb_on_path = shutil.which("adb")
    if adb_on_path:
        return adb_on_path
    for p in _DROIDCAM_ADB_CANDIDATES:
        if p.exists():
            return str(p)
    return None


def setup_droidcam_usb_tunnel(port: int = 4747) -> None:
    """Ensure ADB forwards localhost:<port> -> phone:<port> over USB."""
    adb = _find_adb()
    if adb is None:
        return
    try:
        subprocess.run(
            [adb, "forward", f"tcp:{port}", f"tcp:{port}"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except Exception:
        pass


def normalize_camera_source(
    source: str | int,
    width: int | None = None,
    height: int | None = None,
) -> int | str:
    """Convert CLI camera argument into either an int device index or a DroidCam stream URL."""
    if isinstance(source, int):
        return source

    s = source.strip()
    if s.isdigit():
        return int(s)

    if s.lower() in ("usb", "droidcam", "droidcam-usb"):
        setup_droidcam_usb_tunnel(4747)
        if width and height:
            return f"http://127.0.0.1:4747/mjpegfeed?{width}x{height}"
        return "http://127.0.0.1:4747/video"

    # Convenience: allow bare IP or IP:port (e.g. "192.168.1.50" -> "http://192.168.1.50:4747/video")
    if re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}(:\d+)?", s):
        if ":" not in s:
            s = f"{s}:4747"
        return f"http://{s}/video"

    if s.startswith(("http://", "https://", "rtsp://")):
        if re.fullmatch(r"https?://[^/]+/?", s):
            return s.rstrip("/") + "/video"
        return s

    return s


def rotate_frame(frame: np.ndarray, rotate_deg: int = 0) -> np.ndarray:
    """Rotate frame by 0, 90, 180, or 270 degrees clockwise."""
    code = _ROTATE_CODES.get(rotate_deg % 360)
    return cv2.rotate(frame, code) if code is not None else frame


def _is_solid_green_yuv_zero(frame: np.ndarray) -> bool:
    """Detect solid green (BGR ~ [0, 135, 0]) produced by broken YUV->BGR virtual webcam drivers."""
    if frame.ndim != 3 or frame.shape[2] != 3:
        return False
    mean_b, mean_g, mean_r = frame.mean(axis=(0, 1))
    std = float(frame.std())
    return std < 2.0 and mean_b < 5.0 and 125.0 <= mean_g <= 145.0 and mean_r < 5.0


def _verify_capture(cap: cv2.VideoCapture, warmup_reads: int = 6) -> tuple[bool, tuple[int, int], bool]:
    """Verify a VideoCapture delivers a real frame. Returns (ok, (w, h), is_green_bug)."""
    if not cap.isOpened():
        return False, (0, 0), False
    last_frame = None
    for _ in range(warmup_reads):
        ret, frame = cap.read()
        if ret and frame is not None and frame.size > 0:
            last_frame = frame
    if last_frame is None:
        return False, (0, 0), False
    h, w = last_frame.shape[:2]
    return True, (w, h), _is_solid_green_yuv_zero(last_frame)


def _preflight_droidcam_url(url: str) -> None:
    """Check if DroidCam HTTP endpoint is reachable or returning 'DroidCam is Busy'."""
    if not url.startswith(("http://", "https://")):
        return
    try:
        with urllib.request.urlopen(url, timeout=3) as resp:
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if "text/html" in ctype:
                body = resp.read(2048).decode("utf-8", errors="ignore")
                if "busy" in body.lower():
                    raise RuntimeError(
                        f"DroidCam at '{url}' replied: 'DroidCam is Busy'.\n"
                        "DroidCam only allows ONE connection at a time.\n"
                        "Fix: Click STOP (or close) the DroidCam PC Client app, leave the DroidCam app\n"
                        "open on your phone (connected via USB), and run this command again!"
                    )
    except RuntimeError:
        raise
    except Exception:
        # Let OpenCV attempt the connection and report the final error if unreachable
        pass


def open_camera(
    source: str | int,
    width: int | None = None,
    height: int | None = None,
) -> cv2.VideoCapture:
    """Open a DroidCam USB/Wi-Fi stream or local webcam index with automatic fallback."""
    norm = normalize_camera_source(source, width=width, height=height)

    # Case 1: Network / USB-ADB HTTP stream (DroidCam)
    if isinstance(norm, str):
        _preflight_droidcam_url(norm)
        for backend_name, backend in [("FFMPEG", cv2.CAP_FFMPEG), ("AUTO", cv2.CAP_ANY)]:
            cap = cv2.VideoCapture(norm, backend)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            ok, (w, h), _ = _verify_capture(cap, warmup_reads=5)
            if ok:
                print(f"Opened DroidCam stream: {norm} ({w}x{h}, backend={backend_name})")
                return cap
            cap.release()
        raise RuntimeError(
            f"Cannot open DroidCam stream '{norm}'.\n"
            "Check that:\n"
            "  1) DroidCam app is open on your phone.\n"
            "  2) For USB (--camera usb): USB Debugging is enabled and DroidCam PC Client is STOPPED/closed.\n"
            "  3) For Wi-Fi: phone and PC are on the same network and IP matches the DroidCam app."
        )

    # Case 2: Local or virtual webcam index
    for backend_name, backend in _BACKENDS:
        cap = cv2.VideoCapture(norm, backend)
        if not cap.isOpened():
            cap.release()
            continue

        if width is not None:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height is not None:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        ok, (w, h), is_green = _verify_capture(cap, warmup_reads=8)
        if ok:
            if is_green:
                cap.release()
                raise RuntimeError(
                    f"Camera index {norm} ({backend_name}) returned a solid green YUV-zero screen.\n"
                    "This is a known DroidCam Windows virtual-webcam + OpenCV MSMF driver issue.\n"
                    "Fix: Use DroidCam directly over USB instead of the virtual webcam:\n"
                    "  1) Click STOP or close the DroidCam PC Client.\n"
                    "  2) Keep the phone plugged in via USB with DroidCam app open.\n"
                    "  3) Run with:  --camera usb"
                )
            print(f"Opened camera index {norm} ({w}x{h}, backend={backend_name})")
            return cap
        cap.release()

    raise RuntimeError(
        f"Cannot read frames from camera index {norm} (tried DSHOW, MSMF, AUTO).\n"
        "For DroidCam over USB, close/stop DroidCam PC Client and use:  --camera usb"
    )


def list_cameras(max_index: int = 6) -> None:
    """Probe camera indices and check DroidCam USB availability."""
    print("Scanning available cameras (verifying real frame capture)...")
    found_any = False
    for idx in range(max_index):
        for backend_name, backend in _BACKENDS:
            cap = cv2.VideoCapture(idx, backend)
            ok, (w, h), is_green = _verify_capture(cap, warmup_reads=6)
            cap.release()
            if ok:
                note = " [WARNING: solid green frame - use '--camera usb' for DroidCam!]" if is_green else ""
                print(f"  Camera {idx}: WORKING ({w}x{h}, backend={backend_name}){note}")
                found_any = True
                break
    if not found_any:
        print("  No working local webcam found.")
    print(
        "\nRecommended for DroidCam over USB (no virtual webcam driver / no green screen):\n"
        "  Stop/close DroidCam PC Client, keep DroidCam open on phone, and run with:  --camera usb"
    )
