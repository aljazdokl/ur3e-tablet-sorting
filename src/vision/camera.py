"""Unified camera source helper for DroidCam (USB/Wi-Fi URL or virtual webcam) and standard webcams.

Supports:
  - DroidCam Wi-Fi / USB IP stream: e.g. "http://192.168.1.50:4747/video" or "192.168.1.50"
  - Virtual webcam index (DroidCam Source / OBS / USB webcam): e.g. "0", "1", "2"
  - Optional 90/180/270 degree frame rotation (common with phone cameras)
"""

from __future__ import annotations

import re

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


def normalize_camera_source(source: str | int) -> int | str:
    """Convert CLI camera argument into either an int device index or a DroidCam stream URL."""
    if isinstance(source, int):
        return source

    s = source.strip()
    if s.isdigit():
        return int(s)

    # Convenience: allow bare IP or IP:port (e.g. "192.168.1.50" -> "http://192.168.1.50:4747/video")
    if re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}(:\d+)?", s):
        if ":" not in s:
            s = f"{s}:4747"
        return f"http://{s}/video"

    if s.startswith(("http://", "https://", "rtsp://")):
        # If user pasted http://192.168.x.x:4747 without /video, append /video for DroidCam
        if re.fullmatch(r"https?://[^/]+/?", s):
            return s.rstrip("/") + "/video"
        return s

    return s


def rotate_frame(frame: np.ndarray, rotate_deg: int = 0) -> np.ndarray:
    """Rotate frame by 0, 90, 180, or 270 degrees clockwise."""
    code = _ROTATE_CODES.get(rotate_deg % 360)
    return cv2.rotate(frame, code) if code is not None else frame


def _verify_capture(cap: cv2.VideoCapture, warmup_reads: int = 3) -> tuple[bool, tuple[int, int]]:
    """Verify a VideoCapture actually delivers a non-empty frame (not just isOpened())."""
    if not cap.isOpened():
        return False, (0, 0)
    for _ in range(warmup_reads):
        ret, frame = cap.read()
        if ret and frame is not None and frame.size > 0:
            h, w = frame.shape[:2]
            return True, (w, h)
    return False, (0, 0)


def open_camera(
    source: str | int,
    width: int | None = None,
    height: int | None = None,
) -> cv2.VideoCapture:
    """Open a DroidCam stream URL or local/virtual webcam index with automatic backend fallback."""
    norm = normalize_camera_source(source)

    # Case 1: Network / IP stream (DroidCam Wi-Fi or USB ADB stream)
    if isinstance(norm, str):
        for backend_name, backend in [("FFMPEG", cv2.CAP_FFMPEG), ("AUTO", cv2.CAP_ANY)]:
            cap = cv2.VideoCapture(norm, backend)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            ok, (w, h) = _verify_capture(cap, warmup_reads=5)
            if ok:
                print(f"Opened DroidCam stream: {norm} ({w}x{h}, backend={backend_name})")
                return cap
            cap.release()
        raise RuntimeError(
            f"Cannot open DroidCam stream '{norm}'.\n"
            "Check that:\n"
            "  1) DroidCam app is open on your phone and on the same Wi-Fi network.\n"
            "  2) The URL opens in your browser (e.g. http://<phone-ip>:4747/video).\n"
            "  3) No other app (like DroidCam Client) is blocking the phone stream."
        )

    # Case 2: Local or virtual webcam index (DroidCam Source / OBS / USB camera)
    for backend_name, backend in _BACKENDS:
        cap = cv2.VideoCapture(norm, backend)
        if not cap.isOpened():
            cap.release()
            continue

        # Only apply custom resolution if explicitly requested; DroidCam virtual cams can break otherwise
        if width is not None:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height is not None:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        ok, (w, h) = _verify_capture(cap, warmup_reads=5)
        if ok:
            print(f"Opened camera index {norm} ({w}x{h}, backend={backend_name})")
            return cap
        cap.release()

    raise RuntimeError(
        f"Cannot read frames from camera index {norm} (tried DSHOW, MSMF, AUTO).\n"
        "Tips for DroidCam on Windows:\n"
        "  1) Run '--mode list' to see which camera index delivers frames.\n"
        "  2) Make sure DroidCam Client is connected (showing live video) before running Python.\n"
        "  3) Or bypass the virtual webcam driver completely using DroidCam's Wi-Fi URL:\n"
        "     --camera http://<phone-ip>:4747/video"
    )


def list_cameras(max_index: int = 6) -> None:
    """Probe camera indices 0..max_index-1 and verify which ones actually deliver frames."""
    print("Scanning available cameras (verifying real frame capture)...")
    found_any = False
    for idx in range(max_index):
        for backend_name, backend in _BACKENDS:
            cap = cv2.VideoCapture(idx, backend)
            ok, (w, h) = _verify_capture(cap, warmup_reads=3)
            cap.release()
            if ok:
                print(f"  Camera {idx}: WORKING ({w}x{h}, backend={backend_name})")
                found_any = True
                break
    if not found_any:
        print("  No working local/virtual webcam found.")
    print(
        "\nTip: For DroidCam, you can also connect directly via Wi-Fi without the virtual webcam driver:\n"
        "  --camera http://<phone-ip>:4747/video"
    )
