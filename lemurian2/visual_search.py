# Lemurian 2.0 Studio
# Author: Vincent Ilagan
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .datasets import IMAGE_EXTS


MAX_IMAGES_PER_IDENTITY = 3


def rank_visual_matches(reference: str | Path, index: dict, limit: int = 6) -> list[dict]:
    ref_path = Path(reference)
    if not ref_path.exists() or ref_path.suffix.lower() not in IMAGE_EXTS:
        return []

    ref_feature = _image_feature(ref_path)
    if ref_feature is None:
        return []

    results = []
    for identity in index.get("identities", []):
        best_score = 0.0
        best_asset = ""
        checked = 0
        for asset in identity.get("assets", []):
            if asset.get("kind") != "image":
                continue
            asset_path = Path(asset.get("path", ""))
            if not asset_path.exists():
                continue
            feature = _image_feature(asset_path)
            if feature is None:
                continue
            score = _feature_score(ref_feature, feature)
            checked += 1
            if score > best_score:
                best_score = score
                best_asset = str(asset_path)
            if checked >= MAX_IMAGES_PER_IDENTITY:
                break
        if best_score > 0:
            item = dict(identity)
            item["_visual_score"] = round(float(best_score), 4)
            item["_visual_asset"] = best_asset
            results.append(item)

    results.sort(key=lambda item: (item["_visual_score"], item["stats"]["images"]), reverse=True)
    return results[:limit]


def _image_feature(path: Path) -> dict | None:
    try:
        img = ImageOps.exif_transpose(Image.open(path))
        img.thumbnail((256, 256), Image.Resampling.LANCZOS)
        img = img.convert("RGB")
    except Exception:
        return None

    crop = ImageOps.fit(img, (96, 96), method=Image.Resampling.LANCZOS)
    gray = ImageOps.grayscale(crop.resize((17, 16), Image.Resampling.LANCZOS))
    arr = np.asarray(gray, dtype=np.int16)
    dhash = (arr[:, 1:] > arr[:, :-1]).astype(np.uint8).reshape(-1)

    small = np.asarray(crop.resize((64, 64), Image.Resampling.LANCZOS), dtype=np.uint8)
    hist_parts = []
    for channel in range(3):
        hist, _ = np.histogram(small[:, :, channel], bins=16, range=(0, 256))
        hist = hist.astype(np.float32)
        total = float(hist.sum()) or 1.0
        hist_parts.append(hist / total)
    hist = np.concatenate(hist_parts)
    return {"hash": dhash, "hist": hist}


def _feature_score(a: dict, b: dict) -> float:
    hash_a = a["hash"]
    hash_b = b["hash"]
    hash_similarity = 1.0 - (float(np.count_nonzero(hash_a != hash_b)) / float(hash_a.size))

    hist_a = a["hist"]
    hist_b = b["hist"]
    hist_similarity = float(np.minimum(hist_a, hist_b).sum() / 3.0)

    return (hash_similarity * 0.58) + (hist_similarity * 0.42)
