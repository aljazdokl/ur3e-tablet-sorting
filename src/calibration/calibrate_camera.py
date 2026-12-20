"""Camera lens & work-plane calibration using a 9x6 (20 mm) checkerboard.

Usage:
  1) Lens calibration (intrinsics + distortion):
       python src/calibration/calibrate_camera.py --mode lens --camera 0

  2) Work-plane calibration (pixel -> mm homography on black A4 / tray):
       python src/calibration/calibrate_camera.py --mode plane --camera 0

Controls in preview window:
  SPACE : Capture frame (when checkerboard is detected)
  c     : Run calibration & save (lens mode, need >= 8 captures)
  u     : Toggle undistorted preview (after lens calibration)
  q/ESC : Quit
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

DEFAULT_COLS = 9  # inner corners along width
DEFAULT_ROWS = 6  # inner corners along height
DEFAULT_SQUARE_MM = 20.0

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CALIB_DIR = PROJECT_ROOT / "data" / "calibration"


def build_object_points(cols: int, rows: int, square_mm: float) -> np.ndarray:
    """3D coordinates of checkerboard inner corners in the board plane (Z=0)."""
    objp = np.zeros((cols * rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_mm
    return objp


def find_corners(gray: np.ndarray, pattern_size: tuple[int, int]) -> tuple[bool, np.ndarray | None]:
    """Detect checkerboard inner corners with sub-pixel refinement."""
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
    found, corners = cv2.findChessboardCorners(gray, pattern_size, flags)
    if not found:
        return False, None

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    return True, refined


def open_camera(camera_index: int, width: int | None = None, height: int | None = None) -> cv2.VideoCapture:
    """Open webcam (DirectShow backend on Windows for fast startup with DroidCam)."""
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(
            f"Cannot open camera index {camera_index}. "
            "Make sure DroidCam Client is running or try --camera 0 / --camera 1."
        )
    if width:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    if height:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def list_cameras(max_index: int = 5) -> None:
    """Probe camera indices and print which ones open."""
    print("Scanning available cameras...")
    for idx in range(max_index):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if cap.isOpened():
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            print(f"  Camera {idx}: available ({w}x{h})")
            cap.release()


def run_lens_calibration(
    camera_index: int,
    cols: int,
    rows: int,
    square_mm: float,
    width: int | None,
    height: int | None,
) -> None:
    """Interactive lens calibration capturing multiple views of the checkerboard."""
    CALIB_DIR.mkdir(parents=True, exist_ok=True)
    pattern_size = (cols, rows)
    objp = build_object_points(cols, rows, square_mm)

    obj_points: list[np.ndarray] = []
    img_points: list[np.ndarray] = []
    camera_matrix: np.ndarray | None = None
    dist_coeffs: np.ndarray | None = None
    show_undistorted = False

    cap = open_camera(camera_index, width, height)
    print(f"Lens calibration started (pattern={cols}x{rows}, square={square_mm} mm).")
    print("Controls: SPACE = capture view (aim for 12-20 angles), c = calibrate & save, u = toggle undistort, q = quit")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to read frame from camera.")
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            found, corners = find_corners(gray, pattern_size)

            display = frame.copy()
            if show_undistorted and camera_matrix is not None and dist_coeffs is not None:
                display = cv2.undistort(display, camera_matrix, dist_coeffs)
                cv2.putText(display, "UNDISTORTED PREVIEW", (15, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            elif found and corners is not None:
                cv2.drawChessboardCorners(display, pattern_size, corners, found)

            status = f"Captures: {len(obj_points)} | Board: {'OK' if found else 'not found'} | SPACE:capture  c:calibrate  q:quit"
            cv2.putText(display, status, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0) if found else (0, 120, 255), 2)
            cv2.imshow("Camera Lens Calibration", display)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord(" ") and found and corners is not None:
                obj_points.append(objp.copy())
                img_points.append(corners)
                print(f"Captured view #{len(obj_points)}")
            elif key == ord("u") and camera_matrix is not None:
                show_undistorted = not show_undistorted
            elif key == ord("c"):
                if len(obj_points) < 6:
                    print(f"Need at least 6 captures (currently {len(obj_points)}). Capture more angles first.")
                    continue
                img_size = (gray.shape[1], gray.shape[0])
                rms, camera_matrix, dist_coeffs, _, _ = cv2.calibrateCamera(
                    obj_points, img_points, img_size, None, None
                )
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
                print(f"Calibration complete! RMS reprojection error: {rms:.4f} px")
                print(f"Saved to: {npz_path}")
                show_undistorted = True
    finally:
        cap.release()
        cv2.destroyAllWindows()


def run_plane_calibration(
    camera_index: int,
    cols: int,
    rows: int,
    square_mm: float,
    width: int | None,
    height: int | None,
) -> None:
    """Compute pixel-to-mm homography with the checkerboard lying flat on the work plane."""
    CALIB_DIR.mkdir(parents=True, exist_ok=True)
    pattern_size = (cols, rows)
    world_xy = build_object_points(cols, rows, square_mm)[:, :2]  # (N, 2) in mm

    # Load lens calibration if available so homography is computed on undistorted coordinates
    lens_npz = CALIB_DIR / "camera_calibration.npz"
    camera_matrix = None
    dist_coeffs = None
    if lens_npz.exists():
        data = np.load(lens_npz)
        camera_matrix = data["camera_matrix"]
        dist_coeffs = data["dist_coeffs"]
        print(f"Loaded lens calibration from {lens_npz}")
    else:
        print("Warning: camera_calibration.npz not found. Proceeding without lens undistortion.")

    cap = open_camera(camera_index, width, height)
    print(f"Work-plane calibration started (pattern={cols}x{rows}, square={square_mm} mm).")
    print("Place the checkerboard FLAT on the black A4 paper / tray, then press SPACE to save.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to read frame from camera.")
                break

            if camera_matrix is not None and dist_coeffs is not None:
                frame = cv2.undistort(frame, camera_matrix, dist_coeffs)

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            found, corners = find_corners(gray, pattern_size)

            display = frame.copy()
            if found and corners is not None:
                cv2.drawChessboardCorners(display, pattern_size, corners, found)

            status = f"Board: {'OK - press SPACE to save plane' if found else 'not found'} | q:quit"
            cv2.putText(display, status, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0) if found else (0, 120, 255), 2)
            cv2.imshow("Work-Plane Calibration (Pixel -> mm)", display)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord(" ") and found and corners is not None:
                img_xy = corners.reshape(-1, 2)
                H, _ = cv2.findHomography(img_xy, world_xy, cv2.RANSAC, 3.0)

                # Compute average mm/pixel scale along adjacent corners
                pts_grid = img_xy.reshape(rows, cols, 2)
                dx = np.linalg.norm(pts_grid[:, 1:, :] - pts_grid[:, :-1, :], axis=2)
                dy = np.linalg.norm(pts_grid[1:, :, :] - pts_grid[:-1, :, :], axis=2)
                avg_px_per_square = float(np.mean(np.concatenate([dx.ravel(), dy.ravel()])))
                mm_per_pixel = square_mm / avg_px_per_square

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
                print(f"Work-plane calibration saved to: {npz_path}")
                print(f"Scale: {mm_per_pixel:.4f} mm/px ({1.0 / mm_per_pixel:.2f} px/mm)")
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Camera lens & work-plane calibration (9x6, 20 mm checkerboard).")
    parser.add_argument("--mode", choices=["lens", "plane", "list"], default="lens", help="Calibration mode")
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default: 0)")
    parser.add_argument("--cols", type=int, default=DEFAULT_COLS, help="Inner corners horizontally (default: 9)")
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS, help="Inner corners vertically (default: 6)")
    parser.add_argument("--square-mm", type=float, default=DEFAULT_SQUARE_MM, help="Square size in mm (default: 20.0)")
    parser.add_argument("--width", type=int, default=None, help="Optional capture width")
    parser.add_argument("--height", type=int, default=None, help="Optional capture height")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "list":
        list_cameras()
    elif args.mode == "lens":
        run_lens_calibration(args.camera, args.cols, args.rows, args.square_mm, args.width, args.height)
    elif args.mode == "plane":
        run_plane_calibration(args.camera, args.cols, args.rows, args.square_mm, args.width, args.height)


if __name__ == "__main__":
    main()
