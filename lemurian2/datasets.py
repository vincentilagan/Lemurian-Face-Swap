# Lemurian 2.0 Studio
# Author: Vincent Ilagan
from __future__ import annotations

import json
import time
from pathlib import Path

from .config import INDEX_DIR, TRAINING_DIR


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".exr"}
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".mxf"}
BLEND_EXTS = {".blend"}
MAX_ASSETS_PER_FOLDER = 500
_SCAN_CACHE: dict[str, dict] = {}
STOPWORDS = {
    "gawin", "mong", "yung", "iyong", "ang", "ng", "sa", "si", "ni", "na", "ito", "iyan", "yan",
    "a", "an", "the", "this", "that", "into", "with", "from", "make", "change", "replace", "turn",
    "transform", "convert", "subject", "person", "human", "man", "woman", "boy", "girl", "him", "her",
}


def scan_training_root(root: str | Path | None = None, force: bool = False) -> dict:
    root_path = Path(root) if root else TRAINING_DIR
    root_path.mkdir(parents=True, exist_ok=True)
    cache_key = str(root_path)
    out = INDEX_DIR / "training_index.json"
    if not force:
        cached = _SCAN_CACHE.get(cache_key)
        if cached:
            return cached
        if out.exists():
            try:
                disk_index = json.loads(out.read_text(encoding="utf-8"))
                if disk_index.get("root") == str(root_path):
                    _SCAN_CACHE[cache_key] = disk_index
                    return disk_index
            except Exception:
                pass

    identities = []
    loose_assets = []

    for item in sorted(root_path.iterdir(), key=lambda p: p.name.lower()):
        if item.name.startswith("."):
            continue
        if item.is_dir():
            identities.extend(_discover_identity_folders(item))
        elif item.is_file():
            loose_assets.append(_asset_info(item))

    index = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "root": str(root_path),
        "identity_count": len(identities),
        "loose_asset_count": len(loose_assets),
        "identities": identities,
        "loose_assets": loose_assets,
    }
    out.write_text(json.dumps(index, indent=2), encoding="utf-8")
    _SCAN_CACHE[cache_key] = index
    return index


def match_identity(prompt: str, filename: str = "", index: dict | None = None) -> dict | None:
    index = index or scan_training_root()
    best = None
    for identity in index.get("identities", []):
        score = _score_identity(identity, prompt, filename)
        if score and (best is None or score > best["score"]):
            best = {"score": score, "identity": identity}
    return best["identity"] if best else None


def rank_training_matches(prompt: str, filename: str = "", index: dict | None = None, limit: int = 8) -> list[dict]:
    index = index or scan_training_root()
    scored = []
    for identity in index.get("identities", []):
        score = _score_identity(identity, prompt, filename)
        if score:
            clone = dict(identity)
            clone["_score"] = score
            scored.append(clone)
    scored.sort(key=lambda item: (item["_score"], item["stats"]["images"], item["stats"]["videos"]), reverse=True)
    return scored[:limit]


def _scan_identity_folder(folder: Path) -> dict:
    manifest = _load_manifest(folder)
    counts = {"image": 0, "video": 0, "blend": 0, "metadata": 0, "file": 0}
    files = []
    for path in sorted(folder.rglob("*"), key=lambda p: str(p).lower()):
        if not path.is_file() or any(part.startswith(".") for part in path.relative_to(folder).parts):
            continue
        info = _asset_info(path)
        counts[info["kind"]] = counts.get(info["kind"], 0) + 1
        if len(files) < MAX_ASSETS_PER_FOLDER:
            files.append(info)

    identity_id = manifest.get("id") or _slug(folder.name)
    aliases = manifest.get("aliases") or [folder.name, identity_id]
    return {
        "id": identity_id,
        "display_name": manifest.get("display_name") or folder.name,
        "path": str(folder),
        "aliases": aliases,
        "type": manifest.get("type", "character"),
        "prompt_seed": manifest.get("prompt_seed", ""),
        "style_tags": manifest.get("style_tags", []),
        "stats": {
            "images": counts.get("image", 0),
            "videos": counts.get("video", 0),
            "blends": counts.get("blend", 0),
            "metadata": counts.get("metadata", 0),
            "files": sum(counts.values()),
            "listed_assets": len(files),
        },
        "assets": files,
    }


def _discover_identity_folders(folder: Path) -> list[dict]:
    discovered = []
    if _is_identity_folder(folder):
        return [_scan_identity_folder(folder)]
    for child in sorted(folder.iterdir(), key=lambda p: p.name.lower()):
        if child.name.startswith(".") or not child.is_dir():
            continue
        discovered.extend(_discover_identity_folders(child))
    return discovered


def _is_identity_folder(folder: Path) -> bool:
    if (folder / "identity.json").exists():
        return True
    try:
        for child in folder.iterdir():
            if child.name.startswith("."):
                continue
            if child.is_file() and child.suffix.lower() in (IMAGE_EXTS | VIDEO_EXTS | BLEND_EXTS):
                return True
    except OSError:
        return False
    return False


def _load_manifest(folder: Path) -> dict:
    path = folder / "identity.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _asset_info(path: Path) -> dict:
    ext = path.suffix.lower()
    if ext in IMAGE_EXTS:
        kind = "image"
    elif ext in VIDEO_EXTS:
        kind = "video"
    elif ext in BLEND_EXTS:
        kind = "blend"
    elif ext == ".json":
        kind = "metadata"
    else:
        kind = "file"
    return {
        "name": path.name,
        "path": str(path),
        "kind": kind,
        "bytes": path.stat().st_size,
    }


def _slug(text: str) -> str:
    keep = []
    for ch in text.lower():
        if ch.isalnum():
            keep.append(ch)
        elif keep and keep[-1] != "_":
            keep.append("_")
    return "".join(keep).strip("_") or "identity"


def _score_identity(identity: dict, prompt: str, filename: str = "") -> int:
    query_terms = _expanded_terms(f"{_weighted_lookup_text(prompt)} {filename}")
    if not query_terms:
        return 0
    asset_names = " ".join(asset.get("name", "") for asset in identity.get("assets", [])[:80])
    identity_text = " ".join([
        identity.get("id", ""),
        identity.get("display_name", ""),
        " ".join(identity.get("aliases", [])),
        identity.get("type", ""),
        identity.get("prompt_seed", ""),
        " ".join(identity.get("style_tags", [])),
        Path(identity.get("path", "")).name,
        asset_names,
    ])
    words = set(_tokenize(identity_text))
    score = 0
    for term in query_terms:
        if term in words:
            score += 3
            continue
        if len(term) >= 5 and any((term in word or word in term) and len(word) >= 5 for word in words):
            score += 1
    return score


def _expanded_terms(text: str) -> list[str]:
    terms = set(_tokenize(text))
    joined = " ".join(terms)
    alias_groups = [
        ({"teadybear", "teddybear", "teddy", "bear"}, {"teddy", "bear", "bear", "doll", "plush", "toy"}),
        ({"plushie", "plush"}, {"plush", "toy", "doll"}),
        ({"monster", "monsters", "creature", "creatures"}, {"monster", "creature", "character"}),
        ({"face", "head", "mukha"}, {"face", "head", "identity"}),
    ]
    for triggers, expansions in alias_groups:
        if terms.intersection(triggers) or any(trigger in joined for trigger in triggers):
            terms.update(expansions)
    return [term for term in terms if len(term) >= 3 and term not in STOPWORDS]


def _weighted_lookup_text(prompt: str) -> str:
    text = prompt.lower()
    replacements = []
    tagalog_start = "gawin mong"
    if tagalog_start in text and " yung " in text:
        after = text.split(tagalog_start, 1)[1]
        replacement = after.split(" yung ", 1)[0].strip()
        if replacement:
            replacements.append(replacement)
    marker_patterns = (
        " into ",
        " with ",
        " to ",
        " as ",
    )
    if any(verb in text for verb in ("replace ", "turn ", "transform ", "change ", "convert ")):
        for marker in marker_patterns:
            if marker in text:
                replacement = text.rsplit(marker, 1)[1].strip()
                if replacement:
                    replacements.append(replacement)
                break
    for marker in (" a ", " an "):
        if text.startswith("make ") and marker in text:
            replacement = text.rsplit(marker, 1)[1].strip()
            if replacement:
                replacements.append(replacement)
            break
    if replacements:
        return " ".join(replacements * 3)
    return prompt


def _tokenize(text: str) -> list[str]:
    token = []
    tokens = []
    for ch in text.lower():
        if ch.isalnum():
            token.append(ch)
        else:
            if token:
                tokens.append("".join(token))
                token = []
    if token:
        tokens.append("".join(token))
    return tokens
