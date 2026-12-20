"""Pill & capsule detection pipeline (position, dimensions, orientation).

Implements the 5-step classical computer vision pipeline:
  1. Preprocessing (grayscale, optional undistort, Gaussian blur)
  2. Segmentation (Otsu or Adaptive thresholding + morphological cleanup)
  3. Touching-object separation (Distance Transform + Watershed)
  4. Contour analysis (centroid X/Y, minAreaRect length/width/angle, circularity)
  5. Classification (tablet vs. capsule + optional mm conversion via homography)

Usage:
  Live webcam (DroidCam over USB, Wi-Fi stream, or webcam index):
    python src/vision/detect_pills.py --camera usb
    python src/vision/detect_pills.py --camera http://192.168.1.50:4747/video

  Static image:
    python src/vision/detect_pills.py --image data/samples/test.png

  Synthetic self-test (no camera needed):
    python src/vision/detect_pills.py --synthetic
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.vision.camera import open_camera, rotate_frame

CALIB_DIR = PROJECT_ROOT / "data" / "calibration"
SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"


@dataclass
class DetectedObject:
    obj_id: int
    kind: str  # "tablet" or "capsule"
    size_class: str
    cx_px: float
    cy_px: float
    length_px: float
    width_px: float
    angle_deg: float  # orientation of major axis in [-90, 90)
    circularity: float
    aspect_ratio: float
    area_px: float
    contour: np.ndarray
    x_mm: float | None = None
    y_mm: float | None = None
    length_mm: float | None = None
    width_mm: float | None = None


@dataclass
class CalibrationData:
    camera_matrix: np.ndarray | None = None
    dist_coeffs: np.ndarray | None = None
    homography_px_to_mm: np.ndarray | None = None
    mm_per_pixel: float | None = None


def load_calibration(calib_dir: Path = CALIB_DIR) -> CalibrationData:
    """Load lens and work-plane calibration if available."""
    calib = CalibrationData()
    lens_path = calib_dir / "camera_calibration.npz"
    if lens_path.exists():
        data = np.load(lens_path)
        calib.camera_matrix = data["camera_matrix"]
        calib.dist_coeffs = data["dist_coeffs"]

    plane_path = calib_dir / "plane_calibration.npz"
    if plane_path.exists():
        data = np.load(plane_path)
        calib.homography_px_to_mm = data["homography_px_to_mm"]
        calib.mm_per_pixel = float(data["mm_per_pixel"])

    return calib


def px_to_mm_point(x_px: float, y_px: float, homography: np.ndarray) -> tuple[float, float]:
    """Project a single pixel point (u, v) into work-plane coordinates (X_mm, Y_mm)."""
    pt = np.array([[[x_px, y_px]]], dtype=np.float32)
    mapped = cv2.perspectiveTransform(pt, homography)
    return float(mapped[0, 0, 0]), float(mapped[0, 0, 1])


def classify_size_mm(kind: str, length_mm: float, width_mm: float) -> str:
    """Classify into thesis target dimension brackets when calibrated in mm."""
    if kind == "tablet":
        diam = 0.5 * (length_mm + width_mm)
        if 7.0 <= diam <= 10.5:
            return "tablet_S (8-10mm)"
        if 10.5 < diam <= 15.0:
            return "tablet_L (11-14mm)"
        return f"tablet ({diam:.1f}mm)"
    else:
        if 15.5 <= length_mm <= 19.8:
            return "capsule_S (18mm)"
        if 19.8 < length_mm <= 24.0:
            return "capsule_L (21.7mm)"
        return f"capsule ({length_mm:.1f}x{width_mm:.1f}mm)"


def preprocess(frame: np.ndarray, calib: CalibrationData, blur_ksize: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Step 1: Undistort (if calibrated), convert to grayscale, and smooth noise."""
    work = frame
    if calib.camera_matrix is not None and calib.dist_coeffs is not None:
        work = cv2.undistort(work, calib.camera_matrix, calib.dist_coeffs)

    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY) if work.ndim == 3 else work.copy()
    k = blur_ksize if blur_ksize % 2 == 1 else blur_ksize + 1
    blurred = cv2.GaussianBlur(gray, (k, k), 0)
    return work, blurred


def segment(blurred: np.ndarray, use_adaptive: bool = False) -> np.ndarray:
    """Step 2: Binarize bright pills on dark background and clean mask morphologically."""
    if use_adaptive:
        mask = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 51, -10
        )
    else:
        _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    return mask


def separate_touching_objects(
    frame_bgr: np.ndarray, mask: np.ndarray, dist_peak_ratio: float = 0.65
) -> list[np.ndarray]:
    """Step 3: Separate touching pills using per-component Distance Transform + Watershed.

    Processing each connected component with its own local distance maximum ensures
    narrow capsules (e.g. 6.4 mm wide) are not suppressed by larger tablets (14 mm).
    """
    bgr = frame_bgr if frame_bgr.ndim == 3 else cv2.cvtColor(frame_bgr, cv2.COLOR_GRAY2BGR)
    outer_cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    result_contours: list[np.ndarray] = []
    h, w = mask.shape[:2]

    for cnt in outer_cnts:
        x, y, bw, bh = cv2.boundingRect(cnt)
        pad = 6
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(w, x + bw + pad), min(h, y + bh + pad)

        comp_mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        shifted_cnt = cnt - np.array([[[x0, y0]]])
        cv2.drawContours(comp_mask, [shifted_cnt], -1, 255, -1)

        dist = cv2.distanceTransform(comp_mask, cv2.DIST_L2, 5)
        max_dist = float(dist.max())
        if max_dist <= 0:
            continue

        # Smooth distance ridge slightly so elongated capsules stay a single seed
        dist_smooth = cv2.GaussianBlur(dist, (5, 5), 0)
        _, sure_fg = cv2.threshold(dist_smooth, dist_peak_ratio * max_dist, 255, 0)
        sure_fg = np.uint8(sure_fg)
        fg_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        sure_fg = cv2.morphologyEx(sure_fg, cv2.MORPH_CLOSE, fg_kernel, iterations=2)

        num_labels, markers = cv2.connectedComponents(sure_fg)
        if num_labels <= 2:
            # Single object (background + 1 foreground seed): no split needed
            result_contours.append(cnt)
            continue

        # Multiple seeds detected -> split touching objects with watershed
        sure_bg = cv2.dilate(comp_mask, fg_kernel, iterations=3)
        unknown = cv2.subtract(sure_bg, sure_fg)
        markers = markers + 1
        markers[unknown == 255] = 0

        roi_bgr = bgr[y0:y1, x0:x1].copy()
        markers = cv2.watershed(roi_bgr, markers)

        for label in range(2, num_labels + 1):
            sub_mask = np.uint8(markers == label) * 255
            sub_cnts, _ = cv2.findContours(sub_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if sub_cnts:
                best = max(sub_cnts, key=cv2.contourArea)
                result_contours.append(best + np.array([[[x0, y0]]]))

    return result_contours


def analyze_contours(
    contours: list[np.ndarray],
    calib: CalibrationData,
    min_area_px: float = 200.0,
) -> list[DetectedObject]:
    """Steps 4 & 5: Extract centroid, dimensions, orientation, and classify tablet vs. capsule."""
    results: list[DetectedObject] = []
    obj_id = 1

    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < min_area_px:
            continue

        perimeter = float(cv2.arcLength(cnt, True))
        if perimeter <= 0:
            continue

        moments = cv2.moments(cnt)
        if moments["m00"] == 0:
            continue
        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]

        (_, _), (rw, rh), rect_angle = cv2.minAreaRect(cnt)
        if rw <= 0 or rh <= 0:
            continue

        # Ensure length >= width and compute major-axis angle in [-90, 90)
        if rw >= rh:
            length_px, width_px = float(rw), float(rh)
            angle_deg = float(rect_angle)
        else:
            length_px, width_px = float(rh), float(rw)
            angle_deg = float(rect_angle + 90.0)
        while angle_deg >= 90.0:
            angle_deg -= 180.0
        while angle_deg < -90.0:
            angle_deg += 180.0

        circularity = 4.0 * np.pi * area / (perimeter * perimeter)
        aspect_ratio = length_px / width_px

        # Classification rule: round tablets have high circularity & low aspect ratio
        if aspect_ratio <= 1.35 and circularity >= 0.75:
            kind = "tablet"
        else:
            kind = "capsule"

        x_mm = y_mm = length_mm = width_mm = None
        if calib.homography_px_to_mm is not None:
            x_mm, y_mm = px_to_mm_point(cx, cy, calib.homography_px_to_mm)
        if calib.mm_per_pixel is not None:
            length_mm = length_px * calib.mm_per_pixel
            width_mm = width_px * calib.mm_per_pixel
            size_class = classify_size_mm(kind, length_mm, width_mm)
        else:
            size_class = kind

        results.append(
            DetectedObject(
                obj_id=obj_id,
                kind=kind,
                size_class=size_class,
                cx_px=cx,
                cy_px=cy,
                length_px=length_px,
                width_px=width_px,
                angle_deg=angle_deg,
                circularity=circularity,
                aspect_ratio=aspect_ratio,
                area_px=area,
                contour=cnt,
                x_mm=x_mm,
                y_mm=y_mm,
                length_mm=length_mm,
                width_mm=width_mm,
            )
        )
        obj_id += 1

    return results


def detect_pills(
    frame: np.ndarray,
    calib: CalibrationData,
    use_adaptive: bool = False,
    use_watershed: bool = True,
    min_area_px: float = 200.0,
) -> tuple[np.ndarray, np.ndarray, list[DetectedObject]]:
    """Run full 5-step detection pipeline on a single frame."""
    work, blurred = preprocess(frame, calib)
    mask = segment(blurred, use_adaptive=use_adaptive)

    if use_watershed:
        contours = separate_touching_objects(work, mask)
    else:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = list(contours)

    detections = analyze_contours(contours, calib, min_area_px=min_area_px)
    return work, mask, detections


def draw_detections(frame: np.ndarray, detections: list[DetectedObject]) -> np.ndarray:
    """Overlay contours, centroids, capsule orientation axes, and measurements."""
    vis = frame.copy() if frame.ndim == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

    for obj in detections:
        color = (0, 220, 0) if obj.kind == "tablet" else (255, 160, 0)
        cv2.drawContours(vis, [obj.contour], -1, color, 2)

        cx, cy = int(round(obj.cx_px)), int(round(obj.cy_px))
        cv2.circle(vis, (cx, cy), 4, (0, 0, 255), -1)

        # Draw orientation axis for capsules
        if obj.kind == "capsule":
            rad = np.deg2rad(obj.angle_deg)
            half = obj.length_px * 0.45
            dx, dy = int(round(np.cos(rad) * half)), int(round(np.sin(rad) * half))
            cv2.line(vis, (cx - dx, cy - dy), (cx + dx, cy + dy), (0, 255, 255), 2)

        if obj.x_mm is not None and obj.length_mm is not None and obj.width_mm is not None:
            label = f"#{obj.obj_id} {obj.kind[0].upper()} ({obj.x_mm:.1f},{obj.y_mm:.1f})mm"
            sub = f"{obj.length_mm:.1f}x{obj.width_mm:.1f}mm" + (
                f" {obj.angle_deg:.0f}deg" if obj.kind == "capsule" else ""
            )
        else:
            label = f"#{obj.obj_id} {obj.kind[0].upper()} ({obj.cx_px:.0f},{obj.cy_px:.0f})px"
            sub = f"{obj.length_px:.0f}x{obj.width_px:.0f}px" + (
                f" {obj.angle_deg:.0f}deg" if obj.kind == "capsule" else ""
            )

        cv2.putText(vis, label, (cx - 45, cy - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
        cv2.putText(vis, sub, (cx - 45, cy + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 230, 230), 1, cv2.LINE_AA)

    return vis


def generate_synthetic_test_image() -> tuple[np.ndarray, CalibrationData]:
    """Generate a synthetic 800x600 monochrome scene (0.25 mm/px) with tablets & capsules."""
    mm_per_px = 0.25  # 4 px/mm -> 10mm tablet = 40px diameter, 20mm capsule = 80px length
    img = np.full((600, 800), 25, dtype=np.uint8)

    # Round tablets: (cx, cy, diameter_mm)
    for cx, cy, d_mm in [(150, 150, 9.0), (260, 160, 12.5), (180, 320, 10.0), (222, 320, 10.0)]:
        r = int(round((d_mm / 2.0) / mm_per_px))
        cv2.circle(img, (cx, cy), r, 230, -1, cv2.LINE_AA)

    # Capsules: (cx, cy, length_mm, width_mm, angle_deg)
    for cx, cy, l_mm, w_mm, deg in [(500, 180, 18.0, 6.4, 30), (560, 360, 21.7, 7.6, -45), (380, 440, 18.0, 6.4, 5)]:
        rad = np.deg2rad(deg)
        r = int(round((w_mm / 2.0) / mm_per_px))
        half_span = (l_mm - w_mm) / 2.0 / mm_per_px
        dx, dy = np.cos(rad) * half_span, np.sin(rad) * half_span
        p1 = (int(round(cx - dx)), int(round(cy - dy)))
        p2 = (int(round(cx + dx)), int(round(cy + dy)))
        cv2.line(img, p1, p2, 235, thickness=2 * r, lineType=cv2.LINE_AA)

    # Add realistic slight Gaussian sensor noise
    rng = np.random.default_rng(42)
    noise = rng.normal(0, 4.0, img.shape)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    H = np.array([[mm_per_px, 0.0, 0.0], [0.0, mm_per_px, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    calib = CalibrationData(homography_px_to_mm=H, mm_per_pixel=mm_per_px)
    return img, calib


def run_live(camera_source: str, min_area_px: float, rotate_deg: int = 0) -> None:
    """Run real-time pill detection on a webcam index or DroidCam stream URL."""
    calib = load_calibration()
    print(
        f"Calibration loaded -> lens: {'YES' if calib.camera_matrix is not None else 'NO'}, "
        f"plane (mm): {'YES' if calib.homography_px_to_mm is not None else 'NO'}"
    )

    cap = open_camera(camera_source)

    use_adaptive = False
    use_watershed = True
    show_mask = False
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    print("Controls: t=Otsu/Adaptive | w=Watershed on/off | m=show mask | s=save snapshot | q=quit")

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            frame = rotate_frame(frame, rotate_deg)

            work, mask, detections = detect_pills(
                frame, calib, use_adaptive=use_adaptive, use_watershed=use_watershed, min_area_px=min_area_px
            )
            vis = draw_detections(work, detections)

            tablets = sum(1 for d in detections if d.kind == "tablet")
            capsules = sum(1 for d in detections if d.kind == "capsule")
            hud = (
                f"Tablets: {tablets} | Capsules: {capsules} | "
                f"Thresh: {'Adaptive' if use_adaptive else 'Otsu'} | "
                f"Watershed: {'ON' if use_watershed else 'OFF'}"
            )
            cv2.putText(vis, hud, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            if show_mask:
                mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
                display = np.hstack([vis, mask_bgr])
            else:
                display = vis

            cv2.imshow("Pill & Capsule Detection", display)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("t"):
                use_adaptive = not use_adaptive
            elif key == ord("w"):
                use_watershed = not use_watershed
            elif key == ord("m"):
                show_mask = not show_mask
            elif key == ord("s"):
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                raw_path = SAMPLES_DIR / f"capture_{ts}_raw.png"
                ann_path = SAMPLES_DIR / f"capture_{ts}_detected.png"
                cv2.imwrite(str(raw_path), work)
                cv2.imwrite(str(ann_path), vis)
                print(f"Saved snapshot: {raw_path.name} & {ann_path.name}")
    finally:
        cap.release()
        cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detect tablets and capsules (position, size, orientation).")
    parser.add_argument(
        "--camera",
        type=str,
        default="usb",
        help="DroidCam USB ('usb'), Wi-Fi URL/IP (e.g. 192.168.1.50), or webcam index (e.g. 0)",
    )
    parser.add_argument("--image", type=Path, default=None, help="Run on a static image file instead of webcam")
    parser.add_argument("--synthetic", action="store_true", help="Run self-test on a synthetic test scene")
    parser.add_argument("--no-gui", action="store_true", help="Skip cv2.imshow (useful for headless tests)")
    parser.add_argument("--min-area", type=float, default=200.0, help="Minimum contour area in pixels")
    parser.add_argument("--rotate", type=int, choices=[0, 90, 180, 270], default=0, help="Rotate camera frame clockwise")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.synthetic:
        img, calib = generate_synthetic_test_image()
        work, _, detections = detect_pills(img, calib, use_watershed=True, min_area_px=args.min_area)
        vis = draw_detections(work, detections)
        SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
        out_path = SAMPLES_DIR / "synthetic_test_result.png"
        cv2.imwrite(str(out_path), vis)
        print(f"Synthetic test detected {len(detections)} objects (saved {out_path}):")
        for d in detections:
            print(
                f"  #{d.obj_id}: {d.size_class:<20} | pos=({d.x_mm:6.2f}, {d.y_mm:6.2f}) mm "
                f"| size={d.length_mm:5.2f}x{d.width_mm:5.2f} mm | angle={d.angle_deg:6.1f} deg "
                f"| circ={d.circularity:.2f} AR={d.aspect_ratio:.2f}"
            )
        if not args.no_gui:
            cv2.imshow("Synthetic Test Result", vis)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        return

    if args.image is not None:
        calib = load_calibration()
        img = cv2.imread(str(args.image))
        if img is None:
            raise FileNotFoundError(f"Could not read image: {args.image}")
        work, _, detections = detect_pills(img, calib, min_area_px=args.min_area)
        vis = draw_detections(work, detections)
        print(f"Detected {len(detections)} objects in {args.image}:")
        for d in detections:
            print(f"  #{d.obj_id}: {d.size_class} | px=({d.cx_px:.1f}, {d.cy_px:.1f}) | angle={d.angle_deg:.1f} deg")
        if not args.no_gui:
            cv2.imshow("Pill Detection", vis)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        return

    run_live(args.camera, args.min_area, args.rotate)


if __name__ == "__main__":
    main()
