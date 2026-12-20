"""Real-time pill & capsule detection (position X/Y, dimensions, orientation).

Built for DroidCam Client ('DroidCam Video'), static images, or synthetic self-test.

Pipeline:
  1. Preprocessing (optional lens undistortion, grayscale, Gaussian blur)
  2. Segmentation:
       - "bgsub" (default): Illumination-invariant background subtraction (removes flash
         hotspot glow & uneven lighting, works even when pills cover < 1% of the frame,
         and captures darker colored capsule halves)
       - "adaptive": Local adaptive threshold
       - "otsu": Classic Otsu threshold (useful for thesis comparison)
  3. Touching-object separation (per-component Distance Transform + Watershed)
  4. Contour analysis (centroid X/Y, minAreaRect length/width/angle, circularity)
  5. Classification (tablet vs. capsule + mm conversion via homography + size filtering)

Usage:
  Live DroidCam Client ('DroidCam Video'):
    python src/vision/detect_pills.py --flash

  Static image:
    python src/vision/detect_pills.py --image data/samples/capture.png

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

from src.vision.camera import (
    DEFAULT_DROIDCAM_CONTROL_URL,
    DEFAULT_SOURCE,
    CameraStream,
    FastUndistorter,
    compute_focus_score,
    compute_roi_box,
    hud_scale,
    is_green_driver_frame,
    show_fitted,
    toggle_droidcam_flash,
)

CALIB_DIR = PROJECT_ROOT / "data" / "calibration"
SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"
THRESH_MODES = ("bgsub", "adaptive", "otsu")


@dataclass
class PipelineStages:
    """Intermediate images for inspecting every step of the computer-vision pipeline (keys 1-5)."""

    preprocessed: np.ndarray   # 1: Grayscale + Gaussian blur (after undistort)
    background: np.ndarray     # 2: Estimated smooth lighting background
    signal: np.ndarray         # 3: Contrast signal (bg-subtracted + color saturation lift)
    mask: np.ndarray           # 4: Cleaned binary mask (threshold + morphology)
    distance_vis: np.ndarray   # 5: Distance transform heatmap (input to Watershed)


STAGE_NAMES: dict[int, str] = {
    1: "1/5 Preprocessed (Gray + Blur)",
    2: "2/5 Estimated Background (Lighting)",
    3: "3/5 Contrast Signal (BG-Sub + Color)",
    4: "4/5 Binary Mask (Threshold + Morph)",
    5: "5/5 Distance Transform (Watershed)",
}


@dataclass
class DetectedObject:
    obj_id: int
    kind: str  # "tablet" or "capsule"
    size_class: str
    cx_px: float
    cy_px: float
    length_px: float
    width_px: float
    angle_deg: float  # major-axis orientation in [-90, 90)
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
    undistorter: FastUndistorter | None = None


def load_calibration(calib_dir: Path = CALIB_DIR) -> CalibrationData:
    """Load saved lens and work-plane calibration files if present."""
    calib = CalibrationData()
    lens_path = calib_dir / "camera_calibration.npz"
    if lens_path.exists():
        data = np.load(lens_path)
        calib.camera_matrix = data["camera_matrix"]
        calib.dist_coeffs = data["dist_coeffs"]
        calib.undistorter = FastUndistorter(calib.camera_matrix, calib.dist_coeffs)

    plane_path = calib_dir / "plane_calibration.npz"
    if plane_path.exists():
        data = np.load(plane_path)
        calib.homography_px_to_mm = data["homography_px_to_mm"]
        calib.mm_per_pixel = float(data["mm_per_pixel"])
    return calib


def px_to_mm_point(x_px: float, y_px: float, homography: np.ndarray) -> tuple[float, float]:
    pt = np.array([[[x_px, y_px]]], dtype=np.float32)
    mapped = cv2.perspectiveTransform(pt, homography)
    return float(mapped[0, 0, 0]), float(mapped[0, 0, 1])


def classify_size_mm(kind: str, length_mm: float, width_mm: float) -> str:
    if kind == "tablet":
        diam = 0.5 * (length_mm + width_mm)
        if 7.0 <= diam <= 10.5:
            return "tablet_S (8-10mm)"
        if 10.5 < diam <= 15.0:
            return "tablet_L (11-14mm)"
        return f"tablet ({diam:.1f}mm)"
    if 15.5 <= length_mm <= 19.8:
        return "capsule_S (18mm)"
    if 19.8 < length_mm <= 24.0:
        return "capsule_L (21.7mm)"
    return f"capsule ({length_mm:.1f}x{width_mm:.1f}mm)"


def preprocess(
    frame: np.ndarray, calib: CalibrationData, blur_ksize: int = 5, use_undistort: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Step 1: Fast undistort (if calibrated & enabled), convert to grayscale, and apply Gaussian blur."""
    if not use_undistort:
        work = frame
    elif calib.undistorter is not None:
        work = calib.undistorter.apply(frame)
    elif calib.camera_matrix is not None and calib.dist_coeffs is not None:
        calib.undistorter = FastUndistorter(calib.camera_matrix, calib.dist_coeffs)
        work = calib.undistorter.apply(frame)
    else:
        work = frame

    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY) if work.ndim == 3 else work.copy()
    k = blur_ksize if blur_ksize % 2 == 1 else blur_ksize + 1
    blurred = cv2.GaussianBlur(gray, (k, k), 0)
    return work, blurred


def _estimate_background_fast(img: np.ndarray) -> np.ndarray:
    """Fast illumination background estimate (downscale -> large Gaussian -> upscale).

    Works on both 1-channel (mono) and 3-channel (BGR) images. Removes smooth lighting
    gradients and central flash hotspots while preserving pills/capsules.
    """
    h, w = img.shape[:2]
    ds = 4 if w >= 1000 else 2
    small = cv2.resize(img, (max(1, w // ds), max(1, h // ds)), interpolation=cv2.INTER_AREA)
    sigma = max(14.0, small.shape[1] / 14.0)
    bg_small = cv2.GaussianBlur(small, (0, 0), sigmaX=sigma, sigmaY=sigma)
    return cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)


def _hysteresis_threshold(signal: np.ndarray, high_thresh: int, low_ratio: float = 0.45) -> np.ndarray:
    """Two-level hysteresis threshold: keep weak pixels only when connected to strong seeds.

    Captures darker colored capsule halves (e.g. dark blue half attached to a white half)
    without letting background noise appear on empty black paper.
    """
    low_thresh = max(6, int(round(high_thresh * low_ratio)))
    _, strong = cv2.threshold(signal, high_thresh, 255, cv2.THRESH_BINARY)
    _, weak = cv2.threshold(signal, low_thresh, 255, cv2.THRESH_BINARY)

    num_labels, labels = cv2.connectedComponents(weak)
    if num_labels <= 1:
        return strong

    # Keep every weak connected component that overlaps at least one strong seed pixel
    seed_labels = np.unique(labels[strong > 0])
    seed_labels = seed_labels[seed_labels > 0]
    if seed_labels.size == 0:
        return np.zeros_like(strong)

    keep = np.isin(labels, seed_labels)
    return np.uint8(keep) * 255


def segment(
    blurred_gray: np.ndarray,
    frame_bgr: np.ndarray | None = None,
    mode: str = "bgsub",
    bgsub_thresh: int = 28,
    roi_box: tuple[int, int, int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Step 2: Binarize pills/capsules on dark background.

    Returns (mask, background_gray, signal_gray) — full frame size — for live pipeline inspection.
    """
    h, w = blurred_gray.shape[:2]
    if roi_box is not None:
        x0, y0, x1, y1 = roi_box
        sub_gray = blurred_gray[y0:y1, x0:x1]
        sub_bgr = frame_bgr[y0:y1, x0:x1] if (frame_bgr is not None and frame_bgr.ndim == 3) else None
    else:
        x0, y0, x1, y1 = 0, 0, w, h
        sub_gray = blurred_gray
        sub_bgr = frame_bgr if (frame_bgr is not None and frame_bgr.ndim == 3) else None

    if sub_bgr is not None:
        blur_bgr = cv2.GaussianBlur(sub_bgr, (5, 5), 0)
        bg_bgr = _estimate_background_fast(blur_bgr)
        sub_bg_gray = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2GRAY)
        max_pos = np.max(cv2.subtract(blur_bgr, bg_bgr), axis=2)
        sat_img = np.max(blur_bgr, axis=2) - np.min(blur_bgr, axis=2)
        sat_bg = np.max(bg_bgr, axis=2) - np.min(bg_bgr, axis=2)
        sat_diff = cv2.subtract(sat_img, sat_bg)
        sub_signal = np.maximum(max_pos, sat_diff)
    else:
        sub_bg_gray = _estimate_background_fast(sub_gray)
        sub_signal = cv2.subtract(sub_gray, sub_bg_gray)

    if mode == "bgsub":
        sub_mask = _hysteresis_threshold(sub_signal, high_thresh=bgsub_thresh, low_ratio=0.45)
    elif mode == "adaptive":
        block = max(51, int(round(sub_gray.shape[1] / 16)) | 1)
        sub_mask = cv2.adaptiveThreshold(
            sub_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, -12
        )
    else:  # "otsu"
        _, sub_mask = cv2.threshold(sub_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Scale morphology kernel gently with resolution so cleaning matches pill edge thickness
    k_size = 5 if w < 1500 else 7
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
    sub_mask = cv2.morphologyEx(sub_mask, cv2.MORPH_OPEN, kernel, iterations=2)
    sub_mask = cv2.morphologyEx(sub_mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    if roi_box is not None:
        mask = np.zeros((h, w), dtype=np.uint8)
        bg_full = np.zeros((h, w), dtype=np.uint8)
        sig_full = np.zeros((h, w), dtype=np.uint8)
        mask[y0:y1, x0:x1] = sub_mask
        bg_full[y0:y1, x0:x1] = sub_bg_gray
        sig_full[y0:y1, x0:x1] = sub_signal
        return mask, bg_full, sig_full
    return sub_mask, sub_bg_gray, sub_signal


def separate_touching_objects(
    frame_bgr: np.ndarray, mask: np.ndarray, dist_peak_ratio: float = 0.65
) -> list[np.ndarray]:
    """Step 3: Per-component Distance Transform + Watershed to split touching pills."""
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
        cv2.drawContours(comp_mask, [cnt - np.array([[[x0, y0]]])], -1, 255, -1)

        dist = cv2.distanceTransform(comp_mask, cv2.DIST_L2, 5)
        max_dist = float(dist.max())
        if max_dist <= 0:
            continue

        dist_smooth = cv2.GaussianBlur(dist, (5, 5), 0)
        _, sure_fg = cv2.threshold(dist_smooth, dist_peak_ratio * max_dist, 255, 0)
        sure_fg = np.uint8(sure_fg)
        fg_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        sure_fg = cv2.morphologyEx(sure_fg, cv2.MORPH_CLOSE, fg_kernel, iterations=2)

        num_labels, markers = cv2.connectedComponents(sure_fg)
        if num_labels <= 2:
            result_contours.append(cnt)
            continue

        sure_bg = cv2.dilate(comp_mask, fg_kernel, iterations=3)
        unknown = cv2.subtract(sure_bg, sure_fg)
        markers = markers + 1
        markers[unknown == 255] = 0

        markers = cv2.watershed(bgr[y0:y1, x0:x1].copy(), markers)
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
    min_size_mm: float = 4.0,
    max_size_mm: float = 35.0,
) -> list[DetectedObject]:
    """Steps 4 & 5: Extract centroid, dimensions, orientation, filter impossible sizes, classify."""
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
        kind = "tablet" if (aspect_ratio <= 1.35 and circularity >= 0.75) else "capsule"

        x_mm = y_mm = length_mm = width_mm = None
        if calib.homography_px_to_mm is not None:
            x_mm, y_mm = px_to_mm_point(cx, cy, calib.homography_px_to_mm)
        if calib.mm_per_pixel is not None:
            length_mm = length_px * calib.mm_per_pixel
            width_mm = width_px * calib.mm_per_pixel
            # Reject dust specks or huge non-pill objects (hands, paper edges)
            if width_mm < min_size_mm or length_mm > max_size_mm:
                continue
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


def _make_distance_heatmap(mask: np.ndarray) -> np.ndarray:
    """Visualize Distance Transform (Step 3) as a color heatmap (peaks = pill centers)."""
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    max_d = float(dist.max())
    if max_d > 0:
        norm = np.uint8(np.clip(dist / max_d * 255.0, 0, 255))
    else:
        norm = np.zeros(mask.shape[:2], dtype=np.uint8)
    heat = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
    heat[mask == 0] = (0, 0, 0)
    return heat


def render_pipeline_stage(stages: PipelineStages, stage_num: int, roi_box: tuple[int, int, int, int] | None) -> np.ndarray:
    """Format the selected intermediate stage (1-5) as a labeled BGR image for the bottom panel."""
    if stage_num == 1:
        panel = cv2.cvtColor(stages.preprocessed, cv2.COLOR_GRAY2BGR)
    elif stage_num == 2:
        panel = cv2.cvtColor(stages.background, cv2.COLOR_GRAY2BGR)
    elif stage_num == 3:
        # Boost visibility slightly (0..255) so faint colored capsule contrast is easy to inspect
        panel = cv2.cvtColor(stages.signal, cv2.COLOR_GRAY2BGR)
    elif stage_num == 5:
        panel = stages.distance_vis.copy()
    else:
        panel = cv2.cvtColor(stages.mask, cv2.COLOR_GRAY2BGR)

    fs, ft = hud_scale(panel)
    if roi_box is not None:
        x0, y0, x1, y1 = roi_box
        cv2.rectangle(panel, (x0, y0), (x1, y1), (255, 255, 0), max(2, ft - 1))

    title = f"Stage {STAGE_NAMES.get(stage_num, STAGE_NAMES[4])}   [keys 1-5 to switch, m to hide]"
    _draw_boxed_text(panel, title, (18, int(36 * fs)), fs * 0.78, (0, 255, 255), max(1, ft - 1))
    return panel


def detect_pills(
    frame: np.ndarray,
    calib: CalibrationData,
    thresh_mode: str = "bgsub",
    bgsub_thresh: int = 28,
    use_watershed: bool = True,
    min_area_px: float = 200.0,
    use_undistort: bool = True,
    roi_box: tuple[int, int, int, int] | None = None,
    compute_distance_vis: bool = False,
) -> tuple[np.ndarray, PipelineStages, list[DetectedObject]]:
    work, blurred = preprocess(frame, calib, use_undistort=use_undistort)
    mask, bg_gray, signal_gray = segment(
        blurred, frame_bgr=work, mode=thresh_mode, bgsub_thresh=bgsub_thresh, roi_box=roi_box
    )
    if use_watershed:
        contours = separate_touching_objects(work, mask)
    else:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = list(contours)
    detections = analyze_contours(contours, calib, min_area_px=min_area_px)
    dist_vis = _make_distance_heatmap(mask) if compute_distance_vis else np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
    stages = PipelineStages(
        preprocessed=blurred,
        background=bg_gray,
        signal=signal_gray,
        mask=mask,
        distance_vis=dist_vis,
    )
    return work, stages, detections


def _draw_boxed_text(
    img: np.ndarray,
    text: str,
    org: tuple[int, int],
    font_scale: float,
    text_color: tuple[int, int, int],
    thickness: int,
    bg_color: tuple[int, int, int] = (15, 15, 15),
) -> None:
    """Draw high-contrast text inside a dark solid box so it stays readable over white pills."""
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    pad = max(3, int(round(4 * font_scale)))
    x, y = org
    # Clamp box inside frame boundaries
    h, w = img.shape[:2]
    x = max(pad, min(w - tw - pad - 1, x))
    y = max(th + pad, min(h - baseline - pad - 1, y))

    cv2.rectangle(img, (x - pad, y - th - pad), (x + tw + pad, y + baseline + pad), bg_color, -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_color, thickness, cv2.LINE_AA)


def draw_detections(frame: np.ndarray, detections: list[DetectedObject]) -> np.ndarray:
    """Draw contours, centroids, capsule orientation axes, and high-contrast boxed labels."""
    vis = frame.copy() if frame.ndim == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    k = max(1.0, vis.shape[0] / 720.0)
    line_t = max(2, int(round(2 * k)))
    font_s = 0.48 * k
    sub_s = 0.44 * k
    font_t = max(1, int(round(1.4 * k)))

    for obj in detections:
        color = (0, 230, 80) if obj.kind == "tablet" else (255, 190, 0)
        sub_color = (0, 255, 255)  # bright yellow on dark pill-box (never white-on-white)

        cv2.drawContours(vis, [obj.contour], -1, color, line_t)
        cx, cy = int(round(obj.cx_px)), int(round(obj.cy_px))
        cv2.circle(vis, (cx, cy), max(4, int(round(4 * k))), (0, 0, 255), -1)

        if obj.kind == "capsule":
            rad = np.deg2rad(obj.angle_deg)
            half = obj.length_px * 0.45
            dx, dy = int(round(np.cos(rad) * half)), int(round(np.sin(rad) * half))
            cv2.line(vis, (cx - dx, cy - dy), (cx + dx, cy + dy), (0, 255, 255), line_t)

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

        # Place labels cleanly above and below the contour bounding box (not on top of the white pill)
        bx, by, bw, bh = cv2.boundingRect(obj.contour)
        gap = max(8, int(round(10 * k)))
        _draw_boxed_text(vis, label, (bx, by - gap), font_s, color, font_t)
        _draw_boxed_text(vis, sub, (bx, by + bh + int(round(20 * k))), sub_s, sub_color, font_t)

    return vis


def generate_synthetic_test_image() -> tuple[np.ndarray, CalibrationData]:
    mm_per_px = 0.25
    img = np.full((600, 800), 25, dtype=np.uint8)
    for cx, cy, d_mm in [(150, 150, 9.0), (260, 160, 12.5), (180, 320, 10.0), (222, 320, 10.0)]:
        r = int(round((d_mm / 2.0) / mm_per_px))
        cv2.circle(img, (cx, cy), r, 230, -1, cv2.LINE_AA)
    for cx, cy, l_mm, w_mm, deg in [(500, 180, 18.0, 6.4, 30), (560, 360, 21.7, 7.6, -45), (380, 440, 18.0, 6.4, 5)]:
        rad = np.deg2rad(deg)
        r = int(round((w_mm / 2.0) / mm_per_px))
        half_span = (l_mm - w_mm) / 2.0 / mm_per_px
        dx, dy = np.cos(rad) * half_span, np.sin(rad) * half_span
        cv2.line(img, (int(round(cx - dx)), int(round(cy - dy))), (int(round(cx + dx)), int(round(cy + dy))), 235, 2 * r, cv2.LINE_AA)

    rng = np.random.default_rng(42)
    img = np.clip(img.astype(np.float32) + rng.normal(0, 4.0, img.shape), 0, 255).astype(np.uint8)
    H = np.array([[mm_per_px, 0.0, 0.0], [0.0, mm_per_px, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return img, CalibrationData(homography_px_to_mm=H, mm_per_pixel=mm_per_px)


def run_live(
    source: str,
    min_area_px: float,
    rotate_deg: int,
    flash: bool,
    control_url: str,
    bgsub_thresh: int,
    roi_frac: float,
) -> None:
    calib = load_calibration()
    print(
        f"Calibration loaded -> lens: {'YES' if calib.camera_matrix is not None else 'NO'}, "
        f"plane (mm): {'YES' if calib.homography_px_to_mm is not None else 'NO'}"
    )
    print(
        "Controls: f=flash | u=undistort | t=bgsub/adaptive/otsu | ,/.=thresh | "
        "o=ROI on/off | +/-=ROI size | w=Watershed | m=pipeline view (1-5 stages) | r=rotate | s=save | q=quit"
    )

    has_lens = calib.camera_matrix is not None
    use_undistort = has_lens
    thresh_idx = 0  # default: "bgsub"
    use_watershed = True
    use_roi = True
    show_pipeline = False
    pipeline_stage = 4  # default bottom view: 4 = Binary Mask (keys 1-5 switch stages)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    flash_on = False
    if flash:
        flash_on = toggle_droidcam_flash(control_url)

    try:
        with CameraStream(source, rotate_deg=rotate_deg) as cam:
            while True:
                ok, frame = cam.read()
                if not ok or frame is None:
                    break

                roi_box = compute_roi_box(frame.shape, roi_frac) if use_roi else None
                stages: PipelineStages | None = None

                if is_green_driver_frame(frame):
                    vis = frame.copy()
                    h, w = vis.shape[:2]
                    cv2.rectangle(vis, (20, h // 2 - 55), (w - 20, h // 2 + 55), (20, 20, 20), -1)
                    cv2.putText(
                        vis,
                        "DroidCam Video is outputting GREEN frames. Restart DroidCam Client (File -> Exit).",
                        (35, h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.62,
                        (0, 220, 255),
                        2,
                    )
                    work = frame
                else:
                    thresh_mode = THRESH_MODES[thresh_idx]
                    work, stages, detections = detect_pills(
                        frame,
                        calib,
                        thresh_mode=thresh_mode,
                        bgsub_thresh=bgsub_thresh,
                        use_watershed=use_watershed,
                        min_area_px=min_area_px,
                        use_undistort=use_undistort,
                        roi_box=roi_box,
                        compute_distance_vis=(show_pipeline and pipeline_stage == 5),
                    )
                    vis = draw_detections(work, detections)
                    fs, ft = hud_scale(vis)

                    if roi_box is not None:
                        x0, y0, x1, y1 = roi_box
                        cv2.rectangle(vis, (x0, y0), (x1, y1), (255, 255, 0), max(2, ft - 1))

                    focus = compute_focus_score(work)
                    tablets = sum(1 for d in detections if d.kind == "tablet")
                    capsules = sum(1 for d in detections if d.kind == "capsule")
                    undist_str = f"Undist:{'ON' if use_undistort else 'OFF'}" if has_lens else "Undist:N/A"
                    t_str = f"{thresh_mode}({bgsub_thresh})" if thresh_mode == "bgsub" else thresh_mode
                    roi_str = f"ROI:{int(roi_frac * 100)}%" if use_roi else "ROI:FULL"

                    # Semi-transparent 2-line top HUD panel (Status + Key Legend)
                    line_h = int(38 * fs)
                    panel_h = line_h * 2 + int(16 * fs)
                    overlay = vis.copy()
                    cv2.rectangle(overlay, (0, 0), (vis.shape[1], panel_h), (18, 18, 18), -1)
                    cv2.addWeighted(overlay, 0.75, vis, 0.25, 0, vis)

                    hud = (
                        f"Tablets:{tablets} | Capsules:{capsules} | Focus:{focus:.0f} | "
                        f"{undist_str} | Thresh:{t_str} | {roi_str} | Watershed:{'ON' if use_watershed else 'OFF'}"
                    )
                    legend = (
                        "Keys: f:flash  u:undist  t:mode  ,/.:thresh  o:ROI  +/-:size  "
                        "w:Watershed  m:mask(1-5)  r:rot  s:save  q:quit"
                    )
                    cv2.putText(
                        vis, hud, (18, int(34 * fs)), cv2.FONT_HERSHEY_SIMPLEX, fs * 0.80, (0, 255, 255), ft, cv2.LINE_AA
                    )
                    cv2.putText(
                        vis,
                        legend,
                        (18, int(34 * fs) + line_h),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        fs * 0.66,
                        (220, 220, 220),
                        max(1, ft - 1),
                        cv2.LINE_AA,
                    )

                if show_pipeline and stages is not None:
                    bottom = render_pipeline_stage(stages, pipeline_stage, roi_box)
                    display = np.vstack([vis, bottom])
                    show_fitted("Pill & Capsule Detection", display, max_w=1280, max_h=940)
                else:
                    display = vis
                    show_fitted("Pill & Capsule Detection", display, max_w=1280, max_h=820)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                elif key == ord("f"):
                    if toggle_droidcam_flash(control_url):
                        flash_on = not flash_on
                elif key == ord("u"):
                    if has_lens:
                        use_undistort = not use_undistort
                    else:
                        print("No camera_calibration.npz loaded — run '--mode lens' first.")
                elif key == ord("t"):
                    thresh_idx = (thresh_idx + 1) % len(THRESH_MODES)
                elif key == ord(","):
                    bgsub_thresh = max(8, bgsub_thresh - 3)
                elif key == ord("."):
                    bgsub_thresh = min(150, bgsub_thresh + 3)
                elif key == ord("o"):
                    use_roi = not use_roi
                elif key in (ord("+"), ord("=")):
                    roi_frac = min(0.95, roi_frac + 0.05)
                elif key in (ord("-"), ord("_")):
                    roi_frac = max(0.25, roi_frac - 0.05)
                elif key == ord("w"):
                    use_watershed = not use_watershed
                elif key == ord("m"):
                    show_pipeline = not show_pipeline
                elif key in (ord("1"), ord("2"), ord("3"), ord("4"), ord("5")):
                    pipeline_stage = int(chr(key))
                    show_pipeline = True
                elif key == ord("r"):
                    cam.rotate_deg = (cam.rotate_deg + 90) % 360
                elif key == ord("s"):
                    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                    raw_path = SAMPLES_DIR / f"capture_{ts}_raw.png"
                    ann_path = SAMPLES_DIR / f"capture_{ts}_detected.png"
                    cv2.imwrite(str(raw_path), work)
                    cv2.imwrite(str(ann_path), display)
                    print(f"Saved snapshot: {raw_path.name} & {ann_path.name}")
    finally:
        if flash_on:
            toggle_droidcam_flash(control_url)
        cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detect tablets and capsules (position, size, orientation).")
    parser.add_argument(
        "--source",
        type=str,
        default=DEFAULT_SOURCE,
        help="Camera source (default: 'DroidCam Video', or 'usb-http', URL, or index)",
    )
    parser.add_argument("--image", type=Path, default=None, help="Run on a static image file instead of camera")
    parser.add_argument("--synthetic", action="store_true", help="Run synthetic self-test")
    parser.add_argument("--no-gui", action="store_true", help="Skip cv2.imshow (for headless tests)")
    parser.add_argument("--min-area", type=float, default=200.0, help="Minimum contour area in pixels")
    parser.add_argument("--thresh", type=int, default=28, help="Background-subtraction contrast threshold (default: 28)")
    parser.add_argument("--roi", type=float, default=0.68, help="Centered ROI box fraction of frame (default: 0.68)")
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

    if args.synthetic:
        img, calib = generate_synthetic_test_image()
        work, _, detections = detect_pills(
            img, calib, thresh_mode="bgsub", bgsub_thresh=args.thresh, use_watershed=True, min_area_px=args.min_area
        )
        vis = draw_detections(work, detections)
        SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
        out_path = SAMPLES_DIR / "synthetic_test_result.png"
        cv2.imwrite(str(out_path), vis)
        print(f"Synthetic test detected {len(detections)} objects (saved {out_path}):")
        for d in detections:
            print(
                f"  #{d.obj_id}: {d.size_class:<20} | pos=({d.x_mm:6.2f}, {d.y_mm:6.2f}) mm "
                f"| size={d.length_mm:5.2f}x{d.width_mm:5.2f} mm | angle={d.angle_deg:6.1f} deg"
            )
        if not args.no_gui:
            show_fitted("Synthetic Test Result", vis)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        return

    if args.image is not None:
        calib = load_calibration()
        img = cv2.imread(str(args.image))
        if img is None:
            raise FileNotFoundError(f"Could not read image: {args.image}")
        work, _, detections = detect_pills(
            img, calib, thresh_mode="bgsub", bgsub_thresh=args.thresh, min_area_px=args.min_area
        )
        vis = draw_detections(work, detections)
        print(f"Detected {len(detections)} objects in {args.image}:")
        for d in detections:
            print(f"  #{d.obj_id}: {d.size_class} | px=({d.cx_px:.1f}, {d.cy_px:.1f}) | angle={d.angle_deg:.1f} deg")
        if not args.no_gui:
            show_fitted("Pill Detection", vis)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        return

    run_live(args.source, args.min_area, args.rotate, args.flash, args.droidcam_url, args.thresh, args.roi)


if __name__ == "__main__":
    main()
