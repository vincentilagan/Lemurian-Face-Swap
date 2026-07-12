# Lemurian 2.0 Studio
# Author: Vincent Ilagan
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path


def _enable_cuda_dlls() -> None:
    """onnxruntime-gpu needs cuDNN/cuBLAS DLLs on the search path. torch ships
    them, so expose torch's lib dir before onnxruntime is imported."""
    try:
        import torch
        lib = Path(torch.__file__).resolve().parent / "lib"
        if lib.exists():
            os.add_dll_directory(str(lib))
    except Exception:
        pass


_enable_cuda_dlls()

import cv2
import numpy as np
from insightface.app import FaceAnalysis
from insightface.model_zoo import get_model


LTX_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_ROOT = LTX_ROOT / "models" / "insightface"
DEFAULT_SWAPPER = DEFAULT_MODEL_ROOT / "models" / "inswapper_128" / "inswapper_128.onnx"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".mxf"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Lemurian 2.0 multi-face detection and per-identity face swap.")
    parser.add_argument("--mode", choices=("detect", "swap"), required=True)
    parser.add_argument("--video", required=True)
    parser.add_argument("--faces-dir", required=True, help="Folder for detected face crops + faces.json gallery.")
    parser.add_argument("--assignments", default="", help="swap mode: JSON file mapping cluster ids to reference media.")
    parser.add_argument("--output", default="", help="swap mode: output video path.")
    parser.add_argument("--frame-output", default="")
    parser.add_argument("--mask-output", default="", help="swap mode: LTX attention-mask video. White = follow guide exactly (background); gray over swapped faces = give LTX blending freedom there.")
    parser.add_argument("--model-root", default=str(DEFAULT_MODEL_ROOT))
    parser.add_argument("--swapper", default=str(DEFAULT_SWAPPER))
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--det-size", type=int, default=640)
    parser.add_argument("--sample-frames", type=int, default=36, help="detect mode: frames sampled across the video.")
    parser.add_argument("--similarity", type=float, default=0.42, help="Cosine threshold for same-identity matching.")
    parser.add_argument("--keep-audio", action="store_true", help="swap mode: remux original audio with ffmpeg if available.")
    parser.add_argument("--device", choices=("auto", "gpu", "cpu"), default="auto",
                        help="auto = use GPU (CUDA) if available, else CPU. gpu = force CUDA. cpu = force CPU.")
    return parser.parse_args()


def resolve_providers(device: str) -> tuple[list, str]:
    """Return (onnxruntime providers, human label). Falls back to CPU if CUDA is missing."""
    try:
        import onnxruntime as ort
        available = ort.get_available_providers()
    except Exception:
        available = ["CPUExecutionProvider"]
    has_cuda = "CUDAExecutionProvider" in available
    if device == "cpu":
        return ["CPUExecutionProvider"], "CPU (forced)"
    if device == "gpu":
        if has_cuda:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"], "GPU (CUDA)"
        return ["CPUExecutionProvider"], "CPU (GPU requested but CUDAExecutionProvider not installed)"
    # auto
    if has_cuda:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"], "GPU (CUDA, auto)"
    return ["CPUExecutionProvider"], "CPU (auto; no CUDA provider found)"


def main() -> int:
    args = parse_args()
    video_path = Path(args.video)
    faces_dir = Path(args.faces_dir)
    if not video_path.exists():
        raise RuntimeError(f"Missing video: {video_path}")
    providers, device_label = resolve_providers(args.device)
    ctx_id = 0 if providers and providers[0] == "CUDAExecutionProvider" else -1
    print(f"[device] {device_label} -> providers={providers}", flush=True)
    app = FaceAnalysis(name="buffalo_l", root=str(Path(args.model_root)), providers=providers)
    app.prepare(ctx_id=ctx_id, det_size=(args.det_size, args.det_size))

    if args.mode == "detect":
        return run_detect(args, app, video_path, faces_dir, providers, device_label)
    return run_swap(args, app, video_path, faces_dir, providers, device_label)


# ---------------------------------------------------------------- detect mode

def run_detect(args, app: FaceAnalysis, video_path: Path, faces_dir: Path, providers=None, device_label: str = "") -> int:
    faces_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    limit = total if args.max_frames <= 0 else min(total, args.max_frames)
    sample_count = max(4, args.sample_frames)
    step = max(1, limit // sample_count)

    clusters: list[dict] = []
    sampled = 0
    for frame_index in range(0, limit, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = cap.read()
        if not ok:
            break
        sampled += 1
        for face in app.get(frame):
            embedding = normed(face)
            if embedding is None:
                continue
            cluster = best_cluster(clusters, embedding, args.similarity)
            if cluster is None:
                cluster = {
                    "id": len(clusters),
                    "embeddings": [],
                    "count": 0,
                    "best_area": -1.0,
                    "best_crop": None,
                    "first_frame": frame_index,
                    "last_frame": frame_index,
                }
                clusters.append(cluster)
            cluster["embeddings"].append(embedding)
            cluster["count"] += 1
            cluster["last_frame"] = frame_index
            area = face_area(face)
            if area > cluster["best_area"]:
                cluster["best_area"] = area
                cluster["best_crop"] = crop_face(frame, face)
    cap.release()

    # Drop one-off detections (glitches) only when real clusters exist.
    solid = [c for c in clusters if c["count"] >= 2] or clusters
    gallery = []
    for new_id, cluster in enumerate(sorted(solid, key=lambda c: c["count"], reverse=True)):
        crop_path = faces_dir / f"face_{new_id:02d}.jpg"
        if cluster["best_crop"] is not None:
            cv2.imwrite(str(crop_path), cluster["best_crop"])
        centroid = np.mean(np.stack(cluster["embeddings"]), axis=0)
        centroid = centroid / (np.linalg.norm(centroid) + 1e-8)
        gallery.append({
            "id": new_id,
            "crop": str(crop_path),
            "appearances": cluster["count"],
            "first_frame": cluster["first_frame"],
            "last_frame": cluster["last_frame"],
            "centroid": [round(float(v), 6) for v in centroid.tolist()],
        })

    report = {
        "video": str(video_path),
        "device": device_label,
        "frames_total": total,
        "frames_sampled": sampled,
        "similarity_threshold": args.similarity,
        "face_count": len(gallery),
        "faces": gallery,
    }
    (faces_dir / "faces.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "faces"} | {
        "faces": [{k: v for k, v in f.items() if k != "centroid"} for f in gallery]
    }, indent=2))
    return 0


# ------------------------------------------------------------------ swap mode

def run_swap(args, app: FaceAnalysis, video_path: Path, faces_dir: Path, providers=None, device_label: str = "") -> int:
    if not args.output:
        raise RuntimeError("swap mode needs --output")
    if not args.assignments:
        raise RuntimeError("swap mode needs --assignments JSON")
    output_path = Path(args.output)
    frame_output = Path(args.frame_output) if args.frame_output else output_path.with_suffix(".jpg")
    swapper_path = Path(args.swapper)
    if not swapper_path.exists():
        raise RuntimeError(f"Missing InsightFace swapper model: {swapper_path}")

    gallery_file = faces_dir / "faces.json"
    if not gallery_file.exists():
        raise RuntimeError(f"Run --mode detect first. Missing gallery: {gallery_file}")
    gallery = json.loads(gallery_file.read_text(encoding="utf-8"))
    centroids = {int(f["id"]): np.asarray(f["centroid"], dtype=np.float32) for f in gallery["faces"]}

    assignments_raw = json.loads(Path(args.assignments).read_text(encoding="utf-8"))
    # {"assignments": [{"face_id": 0, "reference": "path"}, ...]}
    swapper = get_model(str(swapper_path), providers=providers or ["CPUExecutionProvider"])
    if swapper is None:
        raise RuntimeError(f"Could not load swapper model: {swapper_path}")

    source_faces: dict[int, object] = {}
    reference_info: dict[int, str] = {}
    for item in assignments_raw.get("assignments", []):
        face_id = int(item["face_id"])
        if face_id not in centroids:
            raise RuntimeError(f"Assignment for unknown face id {face_id}. Re-run detection.")
        reference = Path(item["reference"])
        source_faces[face_id] = load_reference_face(app, reference)
        reference_info[face_id] = str(reference)
    if not source_faces:
        raise RuntimeError("No face assignments found in the assignments JSON.")

    threshold = float(assignments_raw.get("similarity", args.similarity))
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    limit = total if args.max_frames <= 0 else min(total, args.max_frames)
    raw_output = output_path.with_name(f"{output_path.stem}_video_only{output_path.suffix}") if args.keep_audio else output_path
    writer = cv2.VideoWriter(str(raw_output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not create output video: {raw_output}")
    mask_writer = None
    mask_output = Path(args.mask_output) if args.mask_output else None
    if mask_output:
        mask_output.parent.mkdir(parents=True, exist_ok=True)
        mask_writer = cv2.VideoWriter(str(mask_output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height), isColor=True)
        if not mask_writer.isOpened():
            raise RuntimeError(f"Could not create mask video: {mask_output}")

    swaps_per_face = {face_id: 0 for face_id in source_faces}
    frames_with_swap = 0
    written = 0
    preview_written = False
    frame = None
    for frame_index in range(limit):
        ok, frame = cap.read()
        if not ok:
            break
        faces = app.get(frame)
        swapped_this_frame = False
        # Attention semantics: white = full conditioning (keep scene), gray on
        # swapped faces = partial freedom so LTX can blend them realistically.
        mask_frame = np.full((height, width, 3), 255, dtype=np.uint8) if mask_writer is not None else None
        for face in faces:
            embedding = normed(face)
            if embedding is None:
                continue
            face_id, similarity = nearest_centroid(centroids, embedding)
            if face_id is None or similarity < threshold:
                continue
            source = source_faces.get(face_id)
            if source is None:
                continue  # detected identity is intentionally kept original
            frame = swapper.get(frame, face, source, paste_back=True)
            swaps_per_face[face_id] += 1
            swapped_this_frame = True
            if mask_frame is not None:
                draw_face_mask(mask_frame, face)
        if swapped_this_frame:
            frames_with_swap += 1
        if mask_writer is not None and mask_frame is not None:
            # Soft edge so the LTX attention falls off smoothly around the face.
            mask_frame = cv2.GaussianBlur(mask_frame, (31, 31), 0)
            mask_writer.write(mask_frame)
        writer.write(frame)
        written += 1
        if not preview_written and swapped_this_frame and frame_index >= min(8, limit - 1):
            cv2.imwrite(str(frame_output), frame)
            preview_written = True
    writer.release()
    if mask_writer is not None:
        mask_writer.release()
    cap.release()
    if frame is not None and not preview_written:
        cv2.imwrite(str(frame_output), frame)

    audio_remuxed = False
    if args.keep_audio:
        audio_remuxed = remux_audio(video_path, raw_output, output_path)
        if not audio_remuxed:
            shutil.move(str(raw_output), str(output_path))

    report = {
        "video": str(video_path),
        "device": device_label,
        "output": str(output_path),
        "mask_output": str(mask_output) if mask_output else "",
        "preview_frame": str(frame_output),
        "frames_total": total,
        "frames_written": written,
        "frames_with_swap": frames_with_swap,
        "similarity_threshold": threshold,
        "assignments": reference_info,
        "swaps_per_face": {str(k): v for k, v in swaps_per_face.items()},
        "audio_remuxed": audio_remuxed,
        "note": "Lemurian 2.0 multi-identity swap. Unassigned detected faces stay original.",
    }
    output_path.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


# -------------------------------------------------------------------- helpers

def normed(face) -> np.ndarray | None:
    embedding = getattr(face, "embedding", None)
    if embedding is None:
        return None
    embedding = np.asarray(embedding, dtype=np.float32)
    norm = float(np.linalg.norm(embedding))
    if norm <= 1e-8:
        return None
    return embedding / norm


def best_cluster(clusters: list[dict], embedding: np.ndarray, threshold: float) -> dict | None:
    best = None
    best_sim = threshold
    for cluster in clusters:
        centroid = np.mean(np.stack(cluster["embeddings"]), axis=0)
        centroid = centroid / (np.linalg.norm(centroid) + 1e-8)
        sim = float(np.dot(centroid, embedding))
        if sim >= best_sim:
            best_sim = sim
            best = cluster
    return best


def nearest_centroid(centroids: dict[int, np.ndarray], embedding: np.ndarray) -> tuple[int | None, float]:
    best_id = None
    best_sim = -1.0
    for face_id, centroid in centroids.items():
        sim = float(np.dot(centroid, embedding))
        if sim > best_sim:
            best_sim = sim
            best_id = face_id
    return best_id, best_sim


def face_area(face) -> float:
    x1, y1, x2, y2 = face.bbox.astype(float)
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def draw_face_mask(mask_frame: np.ndarray, face, margin: float = 0.28, freedom: int = 90) -> None:
    h, w = mask_frame.shape[:2]
    x1, y1, x2, y2 = face.bbox.astype(float)
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    rx = (x2 - x1) / 2.0 * (1.0 + margin)
    ry = (y2 - y1) / 2.0 * (1.0 + margin)
    cv2.ellipse(
        mask_frame,
        (int(max(0, min(w - 1, cx))), int(max(0, min(h - 1, cy)))),
        (int(rx), int(ry)),
        0, 0, 360, (freedom, freedom, freedom), -1,
    )


def crop_face(frame: np.ndarray, face, margin: float = 0.35) -> np.ndarray:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = face.bbox.astype(float)
    pad_x = (x2 - x1) * margin
    pad_y = (y2 - y1) * margin
    x1 = int(max(0, x1 - pad_x))
    y1 = int(max(0, y1 - pad_y))
    x2 = int(min(w, x2 + pad_x))
    y2 = int(min(h, y2 + pad_y))
    return frame[y1:y2, x1:x2].copy()


def load_reference_face(app: FaceAnalysis, reference_path: Path):
    if not reference_path.exists():
        raise RuntimeError(f"Missing reference: {reference_path}")
    suffix = reference_path.suffix.lower()
    if suffix in IMAGE_EXTS:
        image = cv2.imread(str(reference_path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Could not read reference image: {reference_path}")
        faces = app.get(image)
        if not faces:
            raise RuntimeError(f"No face detected in reference: {reference_path}")
        return max(faces, key=face_area)
    if suffix in VIDEO_EXTS:
        cap = cv2.VideoCapture(str(reference_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open reference video: {reference_path}")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        step = max(1, total // 48) if total else 12
        best_face = None
        best_area = -1.0
        index = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if index % step == 0:
                faces = app.get(frame)
                if faces:
                    face = max(faces, key=face_area)
                    area = face_area(face)
                    if area > best_area:
                        best_face = face
                        best_area = area
            index += 1
        cap.release()
        if best_face is None:
            raise RuntimeError(f"No face detected in reference video: {reference_path}")
        return best_face
    raise RuntimeError(f"Unsupported reference type: {reference_path.suffix}")


def remux_audio(source: Path, video_only: Path, output: Path) -> bool:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    try:
        result = subprocess.run(
            [ffmpeg, "-y", "-i", str(video_only), "-i", str(source),
             "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "copy", "-c:a", "aac", "-shortest", str(output)],
            capture_output=True, text=True, timeout=600,
        )
        if result.returncode == 0 and output.exists():
            video_only.unlink(missing_ok=True)
            return True
    except Exception:
        pass
    return False


if __name__ == "__main__":
    raise SystemExit(main())
