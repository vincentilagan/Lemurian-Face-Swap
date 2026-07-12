# Lemurian 2.0 Studio
# Author: Vincent Ilagan
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from insightface.app import FaceAnalysis
from insightface.model_zoo import get_model


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_ROOT = PROJECT_ROOT / "models" / "insightface"
DEFAULT_SWAPPER = DEFAULT_MODEL_ROOT / "models" / "inswapper_128" / "inswapper_128.onnx"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".mxf"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Lemurian identity-aware face swap preview.")
    parser.add_argument("--video", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--frame-output", default="")
    parser.add_argument("--model-root", default=str(DEFAULT_MODEL_ROOT))
    parser.add_argument("--swapper", default=str(DEFAULT_SWAPPER))
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--det-size", type=int, default=640)
    parser.add_argument("--target", choices=("largest", "center"), default="largest")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    video_path = Path(args.video)
    reference_path = Path(args.reference)
    output_path = Path(args.output)
    frame_output = Path(args.frame_output) if args.frame_output else output_path.with_suffix(".jpg")
    model_root = Path(args.model_root)
    swapper_path = Path(args.swapper)

    if not video_path.exists():
        raise RuntimeError(f"Missing video: {video_path}")
    if not reference_path.exists():
        raise RuntimeError(f"Missing reference: {reference_path}")
    if not swapper_path.exists():
        raise RuntimeError(f"Missing InsightFace swapper model: {swapper_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    app = FaceAnalysis(name="buffalo_l", root=str(model_root), providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(args.det_size, args.det_size))
    swapper = get_model(str(swapper_path), providers=["CPUExecutionProvider"])
    if swapper is None:
        raise RuntimeError(f"Could not load swapper model: {swapper_path}")

    reference, source_face, reference_frame_index = load_reference_face(app, reference_path)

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

    previous_center: np.ndarray | None = None
    swapped_frames = 0
    written = 0
    preview_written = False
    for frame_index in range(limit):
        ok, frame = cap.read()
        if not ok:
            break
        faces = app.get(frame)
        if faces:
            target_face = choose_tracked_face(faces, frame.shape, previous_center, args.target)
            previous_center = face_center(target_face)
            frame = swapper.get(frame, target_face, source_face, paste_back=True)
            swapped_frames += 1
        writer.write(frame)
        written += 1
        if not preview_written and frame_index >= max(0, min(8, limit - 1)):
            cv2.imwrite(str(frame_output), frame)
            preview_written = True

    writer.release()
    cap.release()
    if written and not preview_written:
        cv2.imwrite(str(frame_output), frame)

    report = {
        "video": str(video_path),
        "reference": str(reference_path),
        "reference_frame_index": reference_frame_index,
        "output": str(output_path),
        "preview_frame": str(frame_output),
        "frames_total": total,
        "frames_written": written,
        "faces_swapped": swapped_frames,
        "model_root": str(model_root),
        "swapper": str(swapper_path),
        "note": "Real InsightFace inswapper identity preview. LTX/inpaint/restoration can be added after this stage.",
    }
    output_path.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


def choose_face(faces, image_shape, mode: str):
    if mode == "center":
        center = np.array([image_shape[1] / 2.0, image_shape[0] / 2.0], dtype=np.float32)
        return min(faces, key=lambda face: float(np.linalg.norm(face_center(face) - center)))
    return max(faces, key=face_area)


def load_reference_face(app: FaceAnalysis, reference_path: Path):
    suffix = reference_path.suffix.lower()
    if suffix in IMAGE_EXTS:
        reference = cv2.imread(str(reference_path), cv2.IMREAD_COLOR)
        if reference is None:
            raise RuntimeError(f"Could not read Head / Face reference image: {reference_path}")
        faces = app.get(reference)
        if not faces:
            raise RuntimeError(
                "No face detected in Head / Face reference. Upload a clear front/side face image, "
                "or use a reference video with visible face frames."
            )
        return reference, choose_face(faces, reference.shape, "largest"), 0
    if suffix in VIDEO_EXTS:
        cap = cv2.VideoCapture(str(reference_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open Head / Face reference video: {reference_path}")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        step = max(1, total // 48) if total else 12
        best_frame = None
        best_face = None
        best_area = -1.0
        best_index = -1
        index = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if index % step == 0:
                faces = app.get(frame)
                if faces:
                    face = choose_face(faces, frame.shape, "largest")
                    area = face_area(face)
                    if area > best_area:
                        best_frame = frame.copy()
                        best_face = face
                        best_area = area
                        best_index = index
            index += 1
        cap.release()
        if best_frame is None or best_face is None:
            raise RuntimeError(
                "No face detected in Head / Face reference video. Use a clearer video where the face is visible, "
                "or upload a face photo."
            )
        return best_frame, best_face, best_index
    raise RuntimeError(f"Unsupported Head / Face reference type: {reference_path.suffix}")


def choose_tracked_face(faces, image_shape, previous_center: np.ndarray | None, mode: str):
    if previous_center is None:
        return choose_face(faces, image_shape, mode)
    return min(faces, key=lambda face: float(np.linalg.norm(face_center(face) - previous_center)))


def face_area(face) -> float:
    x1, y1, x2, y2 = face.bbox.astype(float)
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def face_center(face) -> np.ndarray:
    x1, y1, x2, y2 = face.bbox.astype(float)
    return np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0], dtype=np.float32)


if __name__ == "__main__":
    raise SystemExit(main())
