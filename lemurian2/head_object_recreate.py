# Lemurian 2.0 Studio
# Author: Vincent Ilagan
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from insightface.app import FaceAnalysis


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_ROOT = PROJECT_ROOT / "models" / "insightface"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Lemurian non-human head/object replacement preview.")
    parser.add_argument("--video", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--frame-output", default="")
    parser.add_argument("--mask-output", default="")
    parser.add_argument("--guide-frame-output", default="")
    parser.add_argument("--model-root", default=str(DEFAULT_MODEL_ROOT))
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--scale", type=float, default=2.05)
    parser.add_argument("--y-offset", type=float, default=-0.18)
    parser.add_argument("--angle-offset", type=float, default=295.0)
    parser.add_argument("--yaw-range", type=float, default=80.0)
    parser.add_argument("--force-angle", type=float, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    video_path = Path(args.video)
    reference_path = Path(args.reference)
    output_path = Path(args.output)
    frame_output = Path(args.frame_output) if args.frame_output else output_path.with_suffix(".jpg")
    mask_output = Path(args.mask_output) if args.mask_output else None
    guide_frame_output = Path(args.guide_frame_output) if args.guide_frame_output else output_path.with_name(f"{output_path.stem}_guide.jpg")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if mask_output:
        mask_output.parent.mkdir(parents=True, exist_ok=True)

    if not video_path.exists():
        raise RuntimeError(f"Missing source video: {video_path}")
    if not reference_path.exists():
        raise RuntimeError(f"Missing head/object reference: {reference_path}")

    reference_bank = load_reference_bank(reference_path)
    app = FaceAnalysis(name="buffalo_l", root=str(args.model_root), providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(640, 640))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    limit = total if args.max_frames <= 0 else min(total, args.max_frames)
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not create output video: {output_path}")
    mask_writer = None
    if mask_output:
        mask_writer = cv2.VideoWriter(str(mask_output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height), isColor=True)
        if not mask_writer.isOpened():
            raise RuntimeError(f"Could not create mask video: {mask_output}")

    previous_bbox: np.ndarray | None = None
    previous_kps: np.ndarray | None = None
    previous_angle: float | None = None
    written = 0
    replaced = 0
    view_usage: dict[str, int] = {}
    preview_written = False
    for frame_index in range(limit):
        ok, frame = cap.read()
        if not ok:
            break
        faces = app.get(frame)
        face = choose_tracked_face(faces, previous_bbox, frame.shape) if faces else None
        bbox = face.bbox.astype(np.float32) if face is not None else previous_bbox
        kps = getattr(face, "kps", None) if face is not None else previous_kps
        if bbox is not None:
            if previous_bbox is not None:
                bbox = previous_bbox * 0.72 + bbox * 0.28
            previous_bbox = bbox
            if kps is not None:
                previous_kps = np.asarray(kps, dtype=np.float32)
            target_angle = estimate_face_angle(
                previous_kps,
                offset=args.angle_offset,
                yaw_range=args.yaw_range,
                forced=args.force_angle,
                fallback=previous_angle,
            )
            previous_angle = target_angle
            object_rgba, view_info = reference_bank.object_for_angle(target_angle)
            if view_info:
                view_key = str(view_info.get("view", view_info.get("angle", "single")))
                view_usage[view_key] = view_usage.get(view_key, 0) + 1
            frame, head_mask = paste_head_object(frame, object_rgba, bbox, scale=args.scale, y_offset=args.y_offset)
            replaced += 1
        else:
            head_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        writer.write(frame)
        if mask_writer:
            mask_writer.write(cv2.cvtColor(head_mask, cv2.COLOR_GRAY2BGR))
        written += 1
        if not preview_written and frame_index >= max(0, min(8, limit - 1)):
            cv2.imwrite(str(frame_output), frame)
            cv2.imwrite(str(guide_frame_output), cv2.cvtColor(head_mask, cv2.COLOR_GRAY2BGR))
            preview_written = True

    writer.release()
    if mask_writer:
        mask_writer.release()
    cap.release()

    report = {
        "video": str(video_path),
        "reference": str(reference_path),
        "reference_mode": reference_bank.mode,
        "reference_views": len(reference_bank.views),
        "view_usage": view_usage,
        "output": str(output_path),
        "preview_frame": str(frame_output),
        "mask_output": str(mask_output) if mask_output else "",
        "mask_preview_frame": str(guide_frame_output) if mask_output else "",
        "frames_total": total,
        "frames_written": written,
        "head_replaced_frames": replaced,
        "note": "Tracked non-human head/object preview. Luna 360 views are selected by face yaw when a training folder is provided.",
    }
    output_path.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


class ReferenceBank:
    def __init__(self, views: list[dict[str, Any]], mode: str):
        self.views = views
        self.mode = mode
        self._cache: dict[Path, np.ndarray] = {}

    def object_for_angle(self, angle: float) -> tuple[np.ndarray, dict[str, Any]]:
        if not self.views:
            raise RuntimeError("No reference views loaded.")
        view = min(self.views, key=lambda item: angle_distance(angle, float(item.get("angle", 180.0))))
        path = Path(view["image"])
        if path not in self._cache:
            self._cache[path] = load_head_object(path)
        return self._cache[path], view


def load_reference_bank(path: Path) -> ReferenceBank:
    if path.is_dir():
        views = load_luna_views(path)
        if not views:
            raise RuntimeError(f"No Luna 360 render views found in reference folder: {path}")
        return ReferenceBank(views, mode="luna_360_training")
    return ReferenceBank([{"image": path, "angle": 180.0, "view": "single"}], mode="single_image")


def load_luna_views(folder: Path) -> list[dict[str, Any]]:
    views: list[dict[str, Any]] = []
    dataset_files = sorted(folder.glob("*_dataset.json"))
    if dataset_files:
        try:
            dataset = json.loads(dataset_files[0].read_text(encoding="utf-8"))
            for item in dataset.get("items", []):
                image = Path(item.get("image", ""))
                if not image.is_absolute():
                    image = folder / image
                metadata = Path(item.get("metadata", ""))
                if metadata and not metadata.is_absolute():
                    metadata = folder / metadata
                angle = read_view_angle(metadata)
                if angle is None:
                    angle = infer_angle_from_view(int(item.get("view", 0)), int(dataset.get("views", 50) or 50))
                if image.exists():
                    views.append({"image": image, "metadata": metadata, "angle": angle, "view": item.get("view")})
        except Exception:
            views = []
    if not views:
        for image in sorted(folder.glob("*_view*_render.png")):
            metadata = image.with_name(image.name.replace("_render.png", "_meta.json"))
            angle = read_view_angle(metadata)
            view_number = parse_view_number(image.name)
            if angle is None:
                angle = infer_angle_from_view(view_number, 50)
            views.append({"image": image, "metadata": metadata, "angle": angle, "view": view_number})
    return sorted(views, key=lambda item: float(item.get("angle", 0.0)))


def read_view_angle(metadata: Path) -> float | None:
    if not metadata.exists():
        return None
    try:
        data = json.loads(metadata.read_text(encoding="utf-8"))
        return float(data.get("camera", {}).get("angle_deg"))
    except Exception:
        return None


def parse_view_number(name: str) -> int:
    marker = "_view"
    if marker not in name:
        return 0
    try:
        tail = name.split(marker, 1)[1]
        return int(tail.split("_", 1)[0])
    except Exception:
        return 0


def infer_angle_from_view(view: int, total: int) -> float:
    return (float(view) / max(1, total)) * 360.0


def angle_distance(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def load_head_object(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise RuntimeError(f"Could not read reference image: {path}")
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGRA)
    elif image.shape[2] == 3:
        bgr = image
        alpha = estimate_object_alpha(bgr)
        image = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
        image[:, :, 3] = alpha
    elif image.shape[2] == 4:
        alpha = image[:, :, 3]
        visible_ratio = float(np.count_nonzero(alpha > 245)) / max(1, alpha.size)
        if visible_ratio > 0.92:
            image[:, :, 3] = estimate_object_alpha(image[:, :, :3])
    alpha = image[:, :, 3]
    ys, xs = np.where(alpha > 10)
    if len(xs) == 0 or len(ys) == 0:
        raise RuntimeError("Reference image has no usable visible object.")
    x1, x2 = max(0, xs.min() - 12), min(image.shape[1], xs.max() + 13)
    y1, y2 = max(0, ys.min() - 12), min(image.shape[0], ys.max() + 13)
    object_crop = image[y1:y2, x1:x2].copy()

    # For full-body plush references, keep the head/ears area and avoid replacing the whole body.
    h = object_crop.shape[0]
    object_crop = object_crop[: max(12, int(h * 0.43)), :, :]
    return feather_bottom_alpha(object_crop)


def estimate_object_alpha(bgr: np.ndarray) -> np.ndarray:
    background = estimate_background_color(bgr)
    distance = np.linalg.norm(bgr.astype(np.float32) - background.astype(np.float32), axis=2)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    bg_hsv = cv2.cvtColor(np.uint8([[background]]), cv2.COLOR_BGR2HSV)[0, 0]
    value = hsv[:, :, 2].astype(np.int16)
    saturation = hsv[:, :, 1].astype(np.int16)
    value_delta = value - int(bg_hsv[2])
    saturation_delta = saturation - int(bg_hsv[1])
    threshold = max(18.0, float(np.percentile(distance, 72)) * 0.32)
    alpha = np.where(
        (distance > threshold) & ((value_delta > 14) | (saturation_delta > 20)),
        255,
        0,
    ).astype(np.uint8)
    alpha = cv2.medianBlur(alpha, 5)
    return keep_largest_component(alpha)


def estimate_background_color(bgr: np.ndarray) -> np.ndarray:
    h, w = bgr.shape[:2]
    pad = max(8, min(h, w) // 18)
    samples = np.concatenate(
        [
            bgr[:pad, :pad].reshape(-1, 3),
            bgr[:pad, w - pad :].reshape(-1, 3),
            bgr[h - pad :, :pad].reshape(-1, 3),
            bgr[h - pad :, w - pad :].reshape(-1, 3),
        ],
        axis=0,
    )
    return np.median(samples, axis=0)


def keep_largest_component(mask: np.ndarray) -> np.ndarray:
    count, labels, stats, _centers = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    if count <= 1:
        return mask
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    cleaned = np.where(labels == largest, 255, 0).astype(np.uint8)
    kernel = np.ones((5, 5), dtype=np.uint8)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=2)
    cleaned = cv2.dilate(cleaned, kernel, iterations=1)
    return cleaned


def feather_bottom_alpha(rgba: np.ndarray) -> np.ndarray:
    out = rgba.copy()
    h = out.shape[0]
    fade = max(6, int(h * 0.08))
    start = max(0, h - fade)
    ramp = np.linspace(1.0, 0.0, h - start, dtype=np.float32)
    out[start:, :, 3] = (out[start:, :, 3].astype(np.float32) * ramp[:, None]).astype(np.uint8)
    out[:, :, 3] = cv2.GaussianBlur(out[:, :, 3], (0, 0), sigmaX=1.2)
    return out


def choose_tracked_face(faces, previous_bbox: np.ndarray | None, image_shape):
    if previous_bbox is None:
        return max(faces, key=lambda face: bbox_area(face.bbox))
    prev_center = bbox_center(previous_bbox)
    return min(faces, key=lambda face: float(np.linalg.norm(bbox_center(face.bbox) - prev_center)))


def estimate_face_angle(
    kps: np.ndarray | None,
    offset: float,
    yaw_range: float,
    forced: float | None,
    fallback: float | None,
) -> float:
    if forced is not None:
        return forced % 360.0
    if kps is None or len(kps) < 3:
        return fallback if fallback is not None else offset % 360.0
    left_eye = kps[0]
    right_eye = kps[1]
    nose = kps[2]
    eye_center_x = float((left_eye[0] + right_eye[0]) * 0.5)
    eye_span = max(8.0, float(abs(right_eye[0] - left_eye[0])))
    yaw_proxy = np.clip((float(nose[0]) - eye_center_x) / (eye_span * 0.5), -1.0, 1.0)
    return (offset + yaw_proxy * yaw_range) % 360.0


def bbox_area(bbox) -> float:
    x1, y1, x2, y2 = bbox.astype(float)
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def bbox_center(bbox) -> np.ndarray:
    x1, y1, x2, y2 = bbox.astype(float)
    return np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0], dtype=np.float32)


def paste_head_object(frame: np.ndarray, object_rgba: np.ndarray, bbox: np.ndarray, scale: float, y_offset: float) -> tuple[np.ndarray, np.ndarray]:
    x1, y1, x2, y2 = bbox.astype(float)
    face_w = max(20.0, x2 - x1)
    face_h = max(20.0, y2 - y1)
    target_w = int(face_w * scale)
    aspect = object_rgba.shape[0] / max(1, object_rgba.shape[1])
    target_h = int(target_w * aspect)
    resized = cv2.resize(object_rgba, (target_w, target_h), interpolation=cv2.INTER_AREA)

    center_x = int((x1 + x2) * 0.5)
    center_y = int((y1 + y2) * 0.5 + face_h * y_offset)
    left = center_x - target_w // 2
    top = center_y - int(target_h * 0.52)
    return alpha_paste(frame, resized, left, top)


def alpha_paste(frame: np.ndarray, rgba: np.ndarray, left: int, top: int) -> tuple[np.ndarray, np.ndarray]:
    out = frame.copy()
    h, w = frame.shape[:2]
    full_mask = np.zeros((h, w), dtype=np.uint8)
    rh, rw = rgba.shape[:2]
    x1, y1 = max(0, left), max(0, top)
    x2, y2 = min(w, left + rw), min(h, top + rh)
    if x1 >= x2 or y1 >= y2:
        return out, full_mask
    sx1, sy1 = x1 - left, y1 - top
    sx2, sy2 = sx1 + (x2 - x1), sy1 + (y2 - y1)
    src = rgba[sy1:sy2, sx1:sx2, :3].astype(np.float32)
    raw_alpha = rgba[sy1:sy2, sx1:sx2, 3]
    alpha = raw_alpha.astype(np.float32) / 255.0
    alpha = cv2.GaussianBlur(alpha, (0, 0), sigmaX=2.4)
    soft_alpha = np.clip(alpha[..., None], 0.0, 1.0)
    dst = out[y1:y2, x1:x2].astype(np.float32)
    matched = match_patch_color(src, dst, raw_alpha)
    out[y1:y2, x1:x2] = np.clip(matched * soft_alpha + dst * (1.0 - soft_alpha), 0, 255).astype(np.uint8)

    mask_patch = (raw_alpha > 18).astype(np.uint8) * 255
    kernel = np.ones((15, 15), dtype=np.uint8)
    mask_patch = cv2.dilate(mask_patch, kernel, iterations=2)
    mask_patch = cv2.GaussianBlur(mask_patch, (0, 0), sigmaX=8.0)
    full_mask[y1:y2, x1:x2] = np.maximum(full_mask[y1:y2, x1:x2], mask_patch)
    return out, full_mask


def match_patch_color(src: np.ndarray, dst: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    mask = alpha > 32
    if int(mask.sum()) < 64:
        return src
    src_lab = cv2.cvtColor(src.astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
    dst_lab = cv2.cvtColor(dst.astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
    for channel in range(3):
        src_values = src_lab[:, :, channel][mask]
        dst_values = dst_lab[:, :, channel][mask]
        src_mean, src_std = float(src_values.mean()), float(src_values.std() + 1e-4)
        dst_mean, dst_std = float(dst_values.mean()), float(dst_values.std() + 1e-4)
        src_lab[:, :, channel] = (src_lab[:, :, channel] - src_mean) * min(1.35, dst_std / src_std) + dst_mean
    src_lab[:, :, 0] = np.clip(src_lab[:, :, 0], 0, 255)
    src_lab[:, :, 1:] = np.clip(src_lab[:, :, 1:], 0, 255)
    return cv2.cvtColor(src_lab.astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)


if __name__ == "__main__":
    raise SystemExit(main())
