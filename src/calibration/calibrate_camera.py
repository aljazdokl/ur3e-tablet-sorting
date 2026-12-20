"""Camera preview, lens calibration, and work-plane calibration (9x6, 20 mm checkerboard).

Built from scratch for DroidCam Client ('DroidCam Video') with a live manual-focus sharpness meter.

Usage:
  0) Live camera preview + manual-focus sharpness meter:
       python src/calibration/calibrate_camera.py --mode preview

  1) Lens calibration (intrinsics + distortion):
       python src/calibration/calibrate_camera.py --mode lens

  2) Work-plane calibration (pixel -> mm homography on black A4 / tray):
       python src/calibration/calibrate_camera.py --mode plane

Controls:
  SPACE : Capture checkerboard frame (lens / plane mode)
  c     : Compute & save lens calibration (need >= 6 captures)
  u     : Toggle undistorted preview (after lens calibration)
  f     : Toggle phone LED flash (torch) on/off
  r     : Rotate preview 90 degrees clockwise
  z     : Reset focus peak tracker (preview mode)
  h     : Toggle red overexposure highlight (preview mode)
  +/-   : Grow or shrink ROI measurement box (preview mode)
  q/ESC : Quit
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.vision.camera import (
    DEFAULT_DROIDCAM_CONTROL_URL,
    DEFAULT_SOURCE,
    CameraStream,
    FastUndistorter,
    analyze_camera_setup,
    compute_focus_score,
    hud_scale,
    is_green_driver_frame,
    show_fitted,
    toggle_droidcam_flash,
)

DEFAULT_COLS = 9       # inner corners along width
DEFAULT_ROWS = 6       # inner corners along height
DEFAULT_SQUARE_MM = 20.0
CALIB_DIR = PROJECT_ROOT / "data" / "calibration"


def build_object_points(cols: int, rows: int, square_mm: float) -> np.ndarray:
    """3D coordinates of checkerboard inner corners on Z=0 plane (in mm)."""
    objp = np.zeros((cols * rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_mm
    return objp


def find_corners(
    gray: np.ndarray, pattern_size: tuple[int, int], detect_max_width: int = 960
) -> tuple[bool, np.ndarray | None]:
    """Fast checkerboard detection (downscaled search + full-resolution sub-pixel refinement)."""
    h, w = gray.shape[:2]
    scale = min(1.0, detect_max_width / w)
    search_img = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1.0 else gray

    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
    found, corners = cv2.findChessboardCorners(search_img, pattern_size, flags)
    if not found:
        return False, None

    if scale < 1.0:
        corners = corners / np.float32(scale)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    win = max(11, int(round(11 / scale)))
    if win % 2 == 0:
        win += 1
    refined = cv2.cornerSubPix(gray, corners, (win, win), (-1, -1), criteria)
    return True, refined


def draw_green_warning(img: np.ndarray) -> None:
    """Show clear diagnostic overlay if DroidCam Video virtual driver outputs solid green."""
    h, w = img.shape[:2]
    cv2.rectangle(img, (20, h // 2 - 75), (w - 20, h // 2 + 75), (20, 20, 20), -1)
    cv2.rectangle(img, (20, h // 2 - 75), (w - 20, h // 2 + 75), (0, 0, 255), 2)
    lines = [
        "DroidCam Video is outputting a GREEN frame (driver not sending video).",
        "Fix: In DroidCam Client click File -> Exit, reopen DroidCam Client,",
        "and ensure Windows Settings -> Cameras -> DroidCam Video allows multiple apps.",
    ]
    for i, text in enumerate(lines):
        cv2.putText(img, text, (35, h // 2 - 35 + i * 35), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 220, 255), 2)


def load_saved_lens_calibration() -> tuple[np.ndarray | None, np.ndarray | None]:
    """Load saved camera_calibration.npz if available."""
    lens_npz = CALIB_DIR / "camera_calibration.npz"
    if not lens_npz.exists():
        return None, None
    data = np.load(lens_npz)
    return data["camera_matrix"], data["dist_coeffs"]


def run_preview(source: str, rotate_deg: int, flash: bool, control_url: str) -> None:
    """Live DroidCam preview with MF (focus peak), EV (exposure/clipping), and WB (RGB balance) checks."""
    print("Preview started. Place black A4 paper + pills/checkerboard inside the cyan ROI box.")
    print("Controls: f=flash | u=undistort toggle | z=reset focus peak | h=red overexposure mask | +/-=resize ROI | r=rotate | q=quit")
    flash_on = False
    if flash:
        flash_on = toggle_droidcam_flash(control_url)

    camera_matrix, dist_coeffs = load_saved_lens_calibration()
    undistorter = FastUndistorter(camera_matrix, dist_coeffs)
    has_calib = camera_matrix is not None and dist_coeffs is not None
    show_undistorted = False
    if has_calib:
        print("Loaded saved lens calibration (press 'u' to toggle UNDISTORTED vs DISTORTED view).")

    roi_frac = 0.50
    focus_peak = 0.0
    show_clip_mask = False

    try:
        with CameraStream(source, rotate_deg=rotate_deg) as cam:
            while True:
                ok, frame = cam.read()
                if not ok or frame is None:
                    print("Stream ended.")
                    break

                if show_undistorted and has_calib:
                    frame = undistorter.apply(frame)

                display = frame.copy()
                if is_green_driver_frame(frame):
                    draw_green_warning(display)
                else:
                    m = analyze_camera_setup(frame, roi_frac=roi_frac)
                    if m.focus_score > focus_peak:
                        focus_peak = m.focus_score
                    peak_pct = (m.focus_score / focus_peak * 100.0) if focus_peak > 0 else 0.0

                    x0, y0, x1, y1 = m.roi_box
                    # Optional red overlay on blown-out / clipped pixels inside ROI
                    if show_clip_mask:
                        roi_gray = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
                        clipped = roi_gray >= 252
                        display[y0:y1, x0:x1][clipped] = (0, 0, 255)

                    # Draw cyan measurement ROI box (keeps brown chair / outer desk out of measurements)
                    fs, ft = hud_scale(display)
                    box_t = max(2, ft - 1)
                    cv2.rectangle(display, (x0, y0), (x1, y1), (255, 255, 0), box_t)
                    cv2.putText(
                        display,
                        f"Measurement ROI ({int(roi_frac * 100)}%) - fit inside black A4 paper (+/-)",
                        (x0 + 8, max(int(30 * fs), y0 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        fs * 0.72,
                        (255, 255, 0),
                        max(1, ft - 1),
                    )

                    # Semi-transparent top status panel for crisp readability
                    line_h = int(42 * fs)
                    panel_h = line_h * 4 + int(20 * fs)
                    overlay = display.copy()
                    cv2.rectangle(overlay, (0, 0), (display.shape[1], panel_h), (18, 18, 18), -1)
                    cv2.addWeighted(overlay, 0.72, display, 0.28, 0, display)

                    mf_color = (0, 230, 0) if peak_pct >= 93.0 else (0, 200, 255)
                    ev_color = (0, 230, 0) if m.ev_status == "OK" else (0, 80, 255)
                    wb_color = (
                        (0, 230, 0)
                        if m.wb_status == "OK"
                        else ((180, 180, 180) if m.wb_status == "NO WHITE IN ROI" else (0, 200, 255))
                    )

                    wb_vals = (
                        f"R:{m.wb_rgb[0]:.0f} G:{m.wb_rgb[1]:.0f} B:{m.wb_rgb[2]:.0f}"
                        if m.wb_rgb is not None
                        else "put white pill/board in ROI"
                    )

                    view_tag = (
                        f"View: {'UNDISTORTED' if show_undistorted else 'DISTORTED (RAW)'} [u:toggle] | "
                        if has_calib
                        else ""
                    )
                    rows_hud = [
                        (
                            f"MF (Focus): {m.focus_score:.0f} / Peak: {focus_peak:.0f} ({peak_pct:.0f}%)  "
                            f"{'OK' if peak_pct >= 93.0 else 'ADJUST'}   [z:reset peak]",
                            mf_color,
                        ),
                        (
                            f"EV (Exposure): {m.ev_status} | BG:{m.bg_luma:.0f} (15-55)  "
                            f"HI:{m.hi_luma:.0f} (175-245)  Clip:{m.clipped_pct:.2f}%   [h:red clip={'ON' if show_clip_mask else 'OFF'}]",
                            ev_color,
                        ),
                        (
                            f"WB (White Bal): {m.wb_status} ({wb_vals})",
                            wb_color,
                        ),
                        (
                            f"{view_tag}{source} ({frame.shape[1]}x{frame.shape[0]}) | f:flash  z:peak  h:clip  +/-:ROI  r:rot  q:quit",
                            (220, 220, 220),
                        ),
                    ]
                    for idx_r, (txt, col) in enumerate(rows_hud):
                        scale_row = fs * 0.85 if idx_r < 3 else fs * 0.72
                        thick_row = max(1, ft - 1) if idx_r == 3 else ft
                        cv2.putText(
                            display,
                            txt,
                            (20, int(36 * fs) + idx_r * line_h),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            scale_row,
                            col,
                            thick_row,
                            cv2.LINE_AA,
                        )

                show_fitted("DroidCam Preview & Setup Check", display)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                elif key == ord("r"):
                    cam.rotate_deg = (cam.rotate_deg + 90) % 360
                    focus_peak = 0.0
                elif key == ord("z"):
                    focus_peak = 0.0
                elif key == ord("h"):
                    show_clip_mask = not show_clip_mask
                elif key in (ord("+"), ord("=")):
                    roi_frac = min(0.95, roi_frac + 0.05)
                    focus_peak = 0.0
                elif key in (ord("-"), ord("_")):
                    roi_frac = max(0.20, roi_frac - 0.05)
                    focus_peak = 0.0
                elif key == ord("f"):
                    if toggle_droidcam_flash(control_url):
                        flash_on = not flash_on
                elif key == ord("u") and has_calib:
                    show_undistorted = not show_undistorted
                    focus_peak = 0.0
    finally:
        if flash_on:
            toggle_droidcam_flash(control_url)
        cv2.destroyAllWindows()


def run_lens_calibration(
    source: str, cols: int, rows: int, square_mm: float, rotate_deg: int, flash: bool, control_url: str
) -> None:
    """Capture multiple checkerboard angles and compute camera intrinsics + distortion."""
    CALIB_DIR.mkdir(parents=True, exist_ok=True)
    pattern_size = (cols, rows)
    objp = build_object_points(cols, rows, square_mm)

    obj_points: list[np.ndarray] = []
    img_points: list[np.ndarray] = []
    camera_matrix, dist_coeffs = load_saved_lens_calibration()
    undistorter = FastUndistorter(camera_matrix, dist_coeffs)
    show_undistorted = False
    if camera_matrix is not None:
        print("Loaded existing lens calibration (press 'u' anytime to compare UNDISTORTED vs DISTORTED).")

    print(f"Lens calibration started (pattern={cols}x{rows}, square={square_mm} mm).")
    print("Controls: SPACE = capture (12-15 views), c = calibrate & save, u = toggle undistorted/distorted, f = flash, r = rotate, q = quit")

    flash_on = False
    if flash:
        flash_on = toggle_droidcam_flash(control_url)

    try:
        with CameraStream(source, rotate_deg=rotate_deg) as cam:
            while True:
                ok, frame = cam.read()
                if not ok or frame is None:
                    print("Failed to read frame.")
                    break

                display = frame.copy()
                green = is_green_driver_frame(frame)
                found = False
                corners = None

                if green:
                    draw_green_warning(display)
                else:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    found, corners = find_corners(gray, pattern_size)
                    focus = compute_focus_score(gray)

                    fs, ft = hud_scale(display)
                    if show_undistorted and camera_matrix is not None and dist_coeffs is not None:
                        display = undistorter.apply(display)
                        cv2.putText(
                            display,
                            "VIEW: UNDISTORTED  (press 'u' for raw distorted)",
                            (20, int(95 * fs)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            fs,
                            (0, 255, 255),
                            ft,
                        )
                    else:
                        if found and corners is not None:
                            cv2.drawChessboardCorners(display, pattern_size, corners, found)
                        if camera_matrix is not None:
                            cv2.putText(
                                display,
                                "VIEW: DISTORTED / RAW  (press 'u' for undistorted)",
                                (20, int(95 * fs)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                fs,
                                (200, 200, 200),
                                ft,
                            )

                    u_hint = "  u:undist/raw" if camera_matrix is not None else ""
                    status = (
                        f"Captures: {len(obj_points)} | Board: {'OK' if found else 'not found'} | "
                        f"Focus: {focus:.0f} | SPACE:cap  c:save{u_hint}  f:flash  r:rot  q:quit"
                    )
                    color = (0, 255, 0) if found else (0, 165, 255)
                    cv2.putText(display, status, (20, int(45 * fs)), cv2.FONT_HERSHEY_SIMPLEX, fs, color, ft)

                show_fitted("Camera Lens Calibration", display)
                key = cv2.waitKey(1) & 0xFF

                if key in (ord("q"), 27):
                    break
                elif key == ord("r"):
                    cam.rotate_deg = (cam.rotate_deg + 90) % 360
                elif key == ord("f"):
                    if toggle_droidcam_flash(control_url):
                        flash_on = not flash_on
                elif key == ord("u") and has_calib:
                    show_undistorted = not show_undistorted
                    focus_peak = 0.0
                elif key == ord(" ") and found and corners is not None:
                    obj_points.append(objp.copy())
                    img_points.append(corners)
                    print(f"Captured view #{len(obj_points)}")
                elif key == ord("u") and camera_matrix is not None:
                    show_undistorted = not show_undistorted
                elif key == ord("c"):
                    if len(obj_points) < 6:
                        print(f"Need at least 6 captures (have {len(obj_points)}).")
                        continue
                    img_size = (frame.shape[1], frame.shape[0])
                    rms, camera_matrix, dist_coeffs, _, _ = cv2.calibrateCamera(
                        obj_points, img_points, img_size, None, None
                    )
                    undistorter.update(camera_matrix, dist_coeffs)
                    npz_path = CALIB_DIR / "camera_calibration.npz"
                    json_path = CALIB_DIR / "camera_calibration.json"
                    np.savez(
                        npz_path,
                        camera_matrix=camera_matrix,
                        dist_coeffs=dist_coeffs,
                        image_size=np.array(img_size),
                        rms_error=np.array(rms),
                        pattern_size=np.array(pattern_size),
                        square_mm=np.array(square_mm),
                    )
                    json_path.write_text(
                        json.dumps(
                            {
                                "image_size": list(img_size),
                                "rms_reprojection_error_px": float(rms),
                                "pattern_size": list(pattern_size),
                                "square_mm": float(square_mm),
                                "num_views": len(obj_points),
                                "camera_matrix": camera_matrix.tolist(),
                                "dist_coeffs": dist_coeffs.tolist(),
                            },
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                    print(f"Calibration complete! RMS error: {rms:.4f} px -> saved to {npz_path}")
                    show_undistorted = True
    finally:
        if flash_on:
            toggle_droidcam_flash(control_url)
        cv2.destroyAllWindows()


def run_plane_calibration(
    source: str, cols: int, rows: int, square_mm: float, rotate_deg: int, flash: bool, control_url: str
) -> None:
    """Compute pixel -> mm homography with checkerboard flat on the black A4 paper / tray."""
    CALIB_DIR.mkdir(parents=True, exist_ok=True)
    pattern_size = (cols, rows)
    world_xy = build_object_points(cols, rows, square_mm)[:, :2]

    camera_matrix, dist_coeffs = load_saved_lens_calibration()
    has_calib = camera_matrix is not None and dist_coeffs is not None
    if has_calib:
        print(f"Loaded lens calibration from {CALIB_DIR / 'camera_calibration.npz'}")
    else:
        print("Note: camera_calibration.npz not found — calibrating work-plane without lens undistortion.")
    undistorter = FastUndistorter(camera_matrix, dist_coeffs)
    show_undistorted = has_calib

    print("Place the 9x6 (20 mm) checkerboard FLAT on your black A4 paper, then press SPACE to save (u = undistort toggle, f = flash).")

    flash_on = False
    if flash:
        flash_on = toggle_droidcam_flash(control_url)

    try:
        with CameraStream(source, rotate_deg=rotate_deg) as cam:
            while True:
                ok, frame = cam.read()
                if not ok or frame is None:
                    print("Failed to read frame.")
                    break

                if show_undistorted and has_calib:
                    frame = undistorter.apply(frame)

                display = frame.copy()
                found = False
                corners = None

                if is_green_driver_frame(frame):
                    draw_green_warning(display)
                else:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    found, corners = find_corners(gray, pattern_size)
                    if found and corners is not None:
                        cv2.drawChessboardCorners(display, pattern_size, corners, found)

                    fs, ft = hud_scale(display)
                    view_lbl = f"View: {'UNDIST' if show_undistorted else 'RAW'} (u) | " if has_calib else ""
                    status = f"{view_lbl}Board: {'OK - press SPACE to save' if found else 'not found'} | f:flash  r:rot  q:quit"
                    cv2.putText(display, status, (20, int(45 * fs)), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 255, 0) if found else (0, 165, 255), ft)

                show_fitted("Work-Plane Calibration (px -> mm)", display)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                elif key == ord("r"):
                    cam.rotate_deg = (cam.rotate_deg + 90) % 360
                elif key == ord("u") and has_calib:
                    show_undistorted = not show_undistorted
                elif key == ord("f"):
                    if toggle_droidcam_flash(control_url):
                        flash_on = not flash_on
                elif key == ord("u") and has_calib:
                    show_undistorted = not show_undistorted
                    focus_peak = 0.0
                elif key == ord(" ") and found and corners is not None:
                    img_xy = corners.reshape(-1, 2)
                    H, _ = cv2.findHomography(img_xy, world_xy, cv2.RANSAC, 3.0)

                    pts_grid = img_xy.reshape(rows, cols, 2)
                    dx = np.linalg.norm(pts_grid[:, 1:, :] - pts_grid[:, :-1, :], axis=2)
                    dy = np.linalg.norm(pts_grid[1:, :, :] - pts_grid[:-1, :, :], axis=2)
                    avg_px = float(np.mean(np.concatenate([dx.ravel(), dy.ravel()])))
                    mm_per_pixel = square_mm / avg_px

                    npz_path = CALIB_DIR / "plane_calibration.npz"
                    json_path = CALIB_DIR / "plane_calibration.json"
                    np.savez(
                        npz_path,
                        homography_px_to_mm=H,
                        mm_per_pixel=np.array(mm_per_pixel),
                        square_mm=np.array(square_mm),
                        pattern_size=np.array(pattern_size),
                    )
                    json_path.write_text(
                        json.dumps(
                            {
                                "mm_per_pixel": mm_per_pixel,
                                "px_per_mm": 1.0 / mm_per_pixel,
                                "square_mm": float(square_mm),
                                "pattern_size": list(pattern_size),
                                "homography_px_to_mm": H.tolist(),
                            },
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                    print(f"Saved work-plane calibration -> {npz_path} ({mm_per_pixel:.4f} mm/px)")
                    break
    finally:
        if flash_on:
            toggle_droidcam_flash(control_url)
        cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DroidCam preview & 9x6 (20 mm) checkerboard calibration.")
    parser.add_argument("--mode", choices=["preview", "lens", "plane"], default="preview", help="Mode to run")
    parser.add_argument(
        "--source",
        type=str,
        default=DEFAULT_SOURCE,
        help="Camera source (default: 'DroidCam Video', or 'usb-http', URL, or index)",
    )
    parser.add_argument("--cols", type=int, default=DEFAULT_COLS, help="Inner corners horizontally (default: 9)")
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS, help="Inner corners vertically (default: 6)")
    parser.add_argument("--square-mm", type=float, default=DEFAULT_SQUARE_MM, help="Square size in mm (default: 20.0)")
    parser.add_argument("--rotate", type=int, choices=[0, 90, 180, 270], default=0, help="Rotate frame clockwise")
    parser.add_argument("--flash", action="store_true", help="Turn phone LED flash ON at startup (auto-off on exit)")
    parser.add_argument(
        "--droidcam-url",
        type=str,
        default=DEFAULT_DROIDCAM_CONTROL_URL,
        help="DroidCam control URL for flash toggle (default: http://127.0.0.1:4747)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "preview":
        run_preview(args.source, args.rotate, args.flash, args.droidcam_url)
    elif args.mode == "lens":
        run_lens_calibration(args.source, args.cols, args.rows, args.square_mm, args.rotate, args.flash, args.droidcam_url)
    elif args.mode == "plane":
        run_plane_calibration(args.source, args.cols, args.rows, args.square_mm, args.rotate, args.flash, args.droidcam_url)


if __name__ == "__main__":
    main()
