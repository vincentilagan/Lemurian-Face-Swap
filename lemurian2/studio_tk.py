# Lemurian 2.0 Studio
# Author: Vincent Ilagan
from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

from .config import (
    FACES_DIR,
    INSIGHTFACE_DIR,
    LTX_PYTHON,
    LTX_ROOT,
    LTX_RUNTIME_DIR,
    UPLOADS_DIR,
    load_settings,
    save_settings,
)
from .datasets import IMAGE_EXTS, rank_training_matches, scan_training_root
from .visual_search import rank_visual_matches

try:
    from PIL import Image, ImageTk
except Exception:
    Image = None
    ImageTk = None


BG = "#070a0d"
PANEL = "#12191e"
CARD = "#10191f"
LINE = "#344148"
TEXT = "#eef6f4"
MUTED = "#9fb4b0"
ACCENT = "#6ee7c8"
ACCENT_2 = "#ffcd6b"
WARN = "#ff7a7a"
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".mxf"}
PACKAGE_DIR = Path(__file__).resolve().parent
RECREATE_PARTS = [
    ("head_face", "Head / Face", "Face identity, head look, hair reference"),
    ("body_clothes", "Body Clothes", "Clothes, shirt, armor, jacket reference"),
    ("arms", "Arms", "Arm shape, sleeves, gloves reference"),
    ("weapon", "Sword / Weapon", "Sword, gun, staff, handheld prop reference"),
    ("costume", "Costume / Outfit", "Full outfit or character wardrobe reference"),
    ("shoes", "Shoes / Boots", "Footwear reference"),
    ("background", "Background", "Environment, room, city, garden reference"),
    ("objects_props", "Objects / Props", "Object replacement, props, animals, items"),
]


class Lemurian2Studio:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.settings = load_settings()
        self.source_path = tk.StringVar(value="")
        self.reference_path = tk.StringVar(value="")
        self.output_dir = tk.StringVar(value=str(LTX_ROOT / "Test"))
        self.training_root = tk.StringVar(value=str(self.settings["training"]["root"]))
        self.use_training = tk.BooleanVar(value=True)
        self.keep_audio = tk.BooleanVar(value=True)
        self.device_choice = tk.StringVar(value=self.settings.get("faceswap", {}).get("device", "auto"))
        self.gpu_status = tk.StringVar(value="GPU: checking...")
        self.mode = tk.StringVar(value="Prompt to Video")
        self.training_match: dict | None = None
        self.visual_match: dict | None = None
        self.visual_matches: list[dict] = []
        self._visual_cache_key = ""
        self._training_refresh_job: str | None = None
        self.render_process: subprocess.Popen | None = None
        self.preview_images: dict[str, ImageTk.PhotoImage] = {}

        # Multi-face swap state
        self.detected_faces: list[dict] = []
        self.face_assignments: dict[int, str] = {}
        self.faces_dir: Path | None = None
        self.fs_busy = False
        self.last_swap_output: Path | None = None
        self.last_swap_mask: Path | None = None

        # Recreate state
        self.recreate_prompt_text: tk.Text | None = None
        self.recreate_checks: dict[str, tk.BooleanVar] = {}
        self.recreate_refs: dict[str, tk.StringVar] = {}
        self.recreate_thumb_canvases: dict[str, tk.Canvas] = {}

        self._setup()
        self._build()
        self._refresh_training()

    # ------------------------------------------------------------- window/ui

    def _setup(self):
        self.root.title("Lemurian 2.0 - Studio")
        self.root.geometry("1420x860")
        self.root.minsize(1120, 720)
        self.root.configure(bg=BG)
        try:
            self.root.attributes("-alpha", 0.97)
        except tk.TclError:
            pass

    def _build(self):
        header = tk.Frame(self.root, bg="#090c0f", height=70, highlightbackground=LINE, highlightthickness=1)
        header.pack(fill="x")
        header.pack_propagate(False)
        tk.Label(header, text="L2", bg="#102620", fg=ACCENT, width=4, font=("Segoe UI", 16, "bold")).pack(
            side="left", padx=(16, 12), pady=13
        )
        title = tk.Frame(header, bg="#090c0f")
        title.pack(side="left")
        tk.Label(title, text="Lemurian 2.0 Studio", bg="#090c0f", fg=TEXT, font=("Segoe UI", 17, "bold")).pack(anchor="w")
        tk.Label(
            title,
            text="Multi-face detect + assign swap, object recreate connected to LTX, training-data assist",
            bg="#090c0f",
            fg=MUTED,
            font=("Segoe UI", 9),
        ).pack(anchor="w")

        nav = tk.Frame(header, bg="#090c0f")
        nav.pack(side="right", padx=16, pady=14)
        self._tab_button(nav, "Generate").pack(side="left", padx=4)
        self._tab_button(nav, "Multi Face Swap").pack(side="left", padx=4)
        self._tab_button(nav, "Recreate").pack(side="left", padx=4)

        self.pages = {}
        self.content = tk.Frame(self.root, bg=BG)
        self.content.pack(fill="both", expand=True)
        self._build_generate_page()
        self._build_faceswap_page()
        self._build_recreate_page()
        self._show_tab("Multi Face Swap")

    def _tab_button(self, parent: tk.Frame, name: str) -> tk.Button:
        return tk.Button(
            parent,
            text=name,
            command=lambda value=name: self._show_tab(value),
            bg="#1a242a",
            fg=TEXT,
            activebackground="#233039",
            activeforeground=TEXT,
            relief="flat",
            padx=14,
            pady=8,
            font=("Segoe UI", 9, "bold"),
        )

    def _show_tab(self, name: str):
        for page in self.pages.values():
            page.pack_forget()
        page = self.pages.get(name)
        if page:
            page.pack(fill="both", expand=True)
        if name == "Recreate":
            self._refresh_recreate_source()
        if name == "Multi Face Swap":
            self._fs_refresh_source()

    # -------------------------------------------------------- generate page

    def _build_generate_page(self):
        body = tk.Frame(self.content, bg=BG)
        self.pages["Generate"] = body
        left = tk.Frame(body, bg=PANEL, width=390, highlightbackground=LINE, highlightthickness=1)
        left.pack(side="left", fill="y")
        left.pack_propagate(False)
        center = tk.Frame(body, bg=BG)
        center.pack(side="left", fill="both", expand=True)
        right = tk.Frame(body, bg=PANEL, width=430, highlightbackground=LINE, highlightthickness=1)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)

        self._title(left, "Input").pack(anchor="w", padx=18, pady=(18, 8))
        self._field(left, "Source video/image", self.source_path)
        row = tk.Frame(left, bg=PANEL)
        row.pack(fill="x", padx=18, pady=(4, 12))
        self._button(row, "Upload Video/Image", self.choose_source, primary=True).pack(side="left", fill="x", expand=True, padx=(0, 4))
        self._button(row, "Load Test", self.load_test).pack(side="left", fill="x", expand=True, padx=(4, 0))

        self._field(left, "Reference image/video (optional)", self.reference_path)
        row = tk.Frame(left, bg=PANEL)
        row.pack(fill="x", padx=18, pady=(4, 12))
        self._button(row, "Upload Reference", self.choose_reference).pack(side="left", fill="x", expand=True, padx=(0, 4))
        self._button(row, "Clear Ref", lambda: self._set_reference("")).pack(side="left", fill="x", expand=True, padx=(4, 0))

        self._title(left, "Prompt").pack(anchor="w", padx=18, pady=(10, 8))
        self.prompt = tk.Text(left, height=8, bg="#0b1014", fg=TEXT, insertbackground=TEXT, relief="flat", wrap="word")
        self.prompt.pack(fill="x", padx=18)
        self.prompt.bind("<KeyRelease>", lambda _event: self._schedule_training_refresh())

        controls = tk.Frame(left, bg=PANEL)
        controls.pack(fill="x", padx=18, pady=14)
        tk.Checkbutton(
            controls,
            text="Use training data when prompt matches",
            variable=self.use_training,
            command=self._refresh_training,
            bg=PANEL,
            fg=TEXT,
            selectcolor="#0b1014",
            activebackground=PANEL,
            activeforeground=TEXT,
        ).pack(anchor="w")
        tk.OptionMenu(controls, self.mode, "Prompt to Video", "Video to Video", "Image to Video").pack(fill="x", pady=(8, 0))

        self._title(left, "Output").pack(anchor="w", padx=18, pady=(8, 8))
        self._field(left, "Output folder", self.output_dir)
        self._button(left, "Choose Output Folder", self.choose_output).pack(fill="x", padx=18, pady=(4, 10))
        self._button(left, "Generate LTX Sample", lambda: self.render(full=False), primary=True).pack(fill="x", padx=18, pady=(10, 6))
        self._button(left, "Render Full Video", lambda: self.render(full=True)).pack(fill="x", padx=18, pady=6)
        self._button(left, "Stop Render", self.stop_render, danger=True).pack(fill="x", padx=18, pady=6)

        self._title(left, "Settings").pack(anchor="w", padx=18, pady=(12, 8))
        self._field(left, "Training-data folder", self.training_root)
        self._button(left, "Choose / Re-index Training Folder", self.choose_training_root).pack(fill="x", padx=18, pady=(4, 6))

        top = tk.Frame(center, bg=BG)
        top.pack(fill="both", expand=True, padx=16, pady=16)
        self.source_canvas = self._preview_box(top, "SOURCE PREVIEW")
        self.ref_canvas = self._preview_box(top, "REFERENCE / TRAINING PREVIEW")
        self.output_canvas = self._preview_box(center, "REAL OUTPUT PREVIEW", height=300)
        self._draw_empty(self.output_canvas, "No real sample generated yet")

        self._title(right, "Training Data").pack(anchor="w", padx=18, pady=(18, 8))
        self.training_box = tk.Text(right, height=11, bg="#0b1014", fg=TEXT, relief="flat", wrap="word")
        self.training_box.pack(fill="x", padx=18)
        self._title(right, "Preflight / Job").pack(anchor="w", padx=18, pady=(18, 8))
        self.job_box = tk.Text(right, height=16, bg="#0b1014", fg=TEXT, relief="flat", wrap="word")
        self.job_box.pack(fill="both", expand=True, padx=18, pady=(0, 18))

    # ---------------------------------------------------- multi face swap page

    def _build_faceswap_page(self):
        page = tk.Frame(self.content, bg=BG)
        self.pages["Multi Face Swap"] = page

        left = tk.Frame(page, bg=PANEL, width=390, highlightbackground=LINE, highlightthickness=1)
        left.pack(side="left", fill="y")
        left.pack_propagate(False)
        center = tk.Frame(page, bg=BG)
        center.pack(side="left", fill="both", expand=True)

        self._title(left, "Multi Face Swap").pack(anchor="w", padx=18, pady=(18, 6))
        tk.Label(
            left,
            text="1. Upload video  2. Detect Faces  3. Assign a reference to each face you want replaced  4. Swap. Faces without an assignment stay original.",
            bg=PANEL,
            fg=MUTED,
            anchor="w",
            justify="left",
            wraplength=340,
            font=("Segoe UI", 9),
        ).pack(fill="x", padx=18, pady=(0, 10))
        self._field(left, "Source video", self.source_path)
        row = tk.Frame(left, bg=PANEL)
        row.pack(fill="x", padx=18, pady=(4, 12))
        self._button(row, "Upload Video", self.choose_source, primary=True).pack(side="left", fill="x", expand=True, padx=(0, 4))
        self._button(row, "Load Test", self.load_test).pack(side="left", fill="x", expand=True, padx=(4, 0))

        self._button(left, "Detect Faces", self.fs_detect_faces, primary=True).pack(fill="x", padx=18, pady=(4, 10))

        opts = tk.Frame(left, bg=PANEL)
        opts.pack(fill="x", padx=18)
        tk.Checkbutton(
            opts,
            text="Keep original audio (ffmpeg)",
            variable=self.keep_audio,
            bg=PANEL,
            fg=TEXT,
            selectcolor="#0b1014",
            activebackground=PANEL,
            activeforeground=TEXT,
        ).pack(anchor="w")

        proc = tk.Frame(left, bg=PANEL)
        proc.pack(fill="x", padx=18, pady=(8, 0))
        tk.Label(proc, text="Processing device", bg=PANEL, fg=ACCENT, anchor="w", font=("Segoe UI", 9, "bold")).pack(fill="x")
        drow = tk.Frame(proc, bg=PANEL)
        drow.pack(fill="x")
        tk.OptionMenu(drow, self.device_choice, "auto", "gpu", "cpu", command=lambda _v: self._save_device_choice()).pack(side="left")
        self._button(drow, "Detect GPU", self._detect_gpu).pack(side="left", padx=(8, 0))
        tk.Label(proc, textvariable=self.gpu_status, bg=PANEL, fg=MUTED, anchor="w", font=("Segoe UI", 8), wraplength=340, justify="left").pack(fill="x", pady=(2, 0))
        self.root.after(300, self._detect_gpu)

        self._title(left, "Output").pack(anchor="w", padx=18, pady=(12, 8))
        self._field(left, "Output folder", self.output_dir)
        self._button(left, "Choose Output Folder", self.choose_output).pack(fill="x", padx=18, pady=(4, 10))
        self._button(left, "Swap Sample (first 80 frames)", lambda: self.fs_swap(full=False), primary=True).pack(fill="x", padx=18, pady=(8, 6))
        self._button(left, "Swap Full Video", lambda: self.fs_swap(full=True)).pack(fill="x", padx=18, pady=6)
        self._button(left, "Finalize with LTX (AI re-render)", self.fs_finalize_ltx, primary=True).pack(fill="x", padx=18, pady=(10, 6))
        tk.Label(
            left,
            text="Finalize sends the swapped video + face mask to LTX. The final output is LTX-generated (commercial-clean render).",
            bg=PANEL, fg=MUTED, anchor="w", justify="left", wraplength=340, font=("Segoe UI", 8),
        ).pack(fill="x", padx=18)
        self._button(left, "Stop", self.stop_render, danger=True).pack(fill="x", padx=18, pady=6)

        self._title(left, "Job Log").pack(anchor="w", padx=18, pady=(12, 8))
        self.fs_log = tk.Text(left, bg="#0b1014", fg=TEXT, relief="flat", wrap="word")
        self.fs_log.pack(fill="both", expand=True, padx=18, pady=(0, 18))

        top = tk.Frame(center, bg=BG)
        top.pack(fill="x", padx=16, pady=(16, 4))
        self.fs_source_canvas = self._preview_box(top, "SOURCE PREVIEW", height=200)
        self.fs_output_canvas = self._preview_box(top, "SWAP OUTPUT PREVIEW", height=200)
        self._draw_empty(self.fs_output_canvas, "No swap output yet")

        self._title_on(center, "DETECTED FACES - assign who becomes who").pack(anchor="w", padx=24, pady=(10, 4))
        gallery_wrap = tk.Frame(center, bg=BG)
        gallery_wrap.pack(fill="both", expand=True, padx=16, pady=(0, 16))
        self.fs_gallery_canvas = tk.Canvas(gallery_wrap, bg=BG, highlightthickness=0)
        scrollbar = tk.Scrollbar(gallery_wrap, orient="vertical", command=self.fs_gallery_canvas.yview)
        self.fs_gallery_inner = tk.Frame(self.fs_gallery_canvas, bg=BG)
        self.fs_gallery_inner.bind(
            "<Configure>",
            lambda _e: self.fs_gallery_canvas.configure(scrollregion=self.fs_gallery_canvas.bbox("all")),
        )
        self.fs_gallery_canvas.create_window((0, 0), window=self.fs_gallery_inner, anchor="nw")
        self.fs_gallery_canvas.configure(yscrollcommand=scrollbar.set)
        self.fs_gallery_canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        self._fs_gallery_message("Upload a video and click Detect Faces.")

    def _title_on(self, parent, text):
        return tk.Label(parent, text=text, bg=BG, fg=ACCENT, anchor="w", font=("Segoe UI", 10, "bold"))

    def _fs_gallery_message(self, text: str):
        for child in self.fs_gallery_inner.winfo_children():
            child.destroy()
        tk.Label(self.fs_gallery_inner, text=text, bg=BG, fg=MUTED, font=("Segoe UI", 11, "bold")).pack(padx=20, pady=24)

    def _fs_refresh_source(self):
        raw = self.source_path.get().strip()
        path = Path(raw) if raw else Path()
        if raw and path.exists():
            self._draw_file_preview(self.fs_source_canvas, path, path.name)
        else:
            self._draw_empty(self.fs_source_canvas, "Upload source video")

    def _fs_write_log(self, text: str):
        self.fs_log.delete("1.0", "end")
        self.fs_log.insert("1.0", text)

    def _save_device_choice(self):
        self.settings.setdefault("faceswap", {})["device"] = self.device_choice.get()
        save_settings(self.settings)

    def _detect_gpu(self):
        self.gpu_status.set("GPU: checking...")

        def worker():
            script = (
                "import onnxruntime as ort\n"
                "provs = ort.get_available_providers()\n"
                "cuda = 'CUDAExecutionProvider' in provs\n"
                "try:\n"
                "    import torch; name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ''\n"
                "except Exception:\n"
                "    name = ''\n"
                "print(('CUDA' if cuda else 'CPU') + '|' + name)\n"
            )
            label = "GPU: unknown"
            try:
                result = subprocess.run([str(LTX_PYTHON), "-c", script], capture_output=True, text=True, timeout=60)
                out = (result.stdout or "").strip().splitlines()[-1] if result.stdout.strip() else ""
                tag, _, name = out.partition("|")
                if tag == "CUDA":
                    label = f"GPU ready: {name or 'CUDA device'} (onnxruntime-gpu installed)"
                else:
                    label = f"GPU NOT active for faceswap{(' - ' + name) if name else ''}. onnxruntime-gpu not installed; running on CPU."
            except Exception as exc:
                label = f"GPU check failed: {exc}"
            self.root.after(0, lambda: self.gpu_status.set(label))

        threading.Thread(target=worker, daemon=True).start()

    def _fs_engine_base(self) -> list[str]:
        script = PACKAGE_DIR / "face_multi_swap.py"
        return [
            str(LTX_PYTHON),
            str(script),
            "--model-root", str(INSIGHTFACE_DIR),
            "--swapper", str(INSIGHTFACE_DIR / "models" / "inswapper_128" / "inswapper_128.onnx"),
        ]

    def _fs_preflight(self, source: Path) -> tuple[bool, dict]:
        checks = {
            "python_ok": LTX_PYTHON.exists(),
            "script_ok": (PACKAGE_DIR / "face_multi_swap.py").exists(),
            "source_ok": source.exists() and source.suffix.lower() in VIDEO_EXTS,
            "swapper_ok": (INSIGHTFACE_DIR / "models" / "inswapper_128" / "inswapper_128.onnx").exists(),
            "detector_ok": (INSIGHTFACE_DIR / "models" / "buffalo_l" / "det_10g.onnx").exists(),
            "recognition_ok": (INSIGHTFACE_DIR / "models" / "buffalo_l" / "w600k_r50.onnx").exists(),
        }
        result = {**checks, "message": "ready" if all(checks.values()) else "Missing LTX venv, engine script, video, or InsightFace models."}
        return all(checks.values()), result

    def fs_detect_faces(self):
        if self.fs_busy:
            messagebox.showwarning("Busy", "A face job is already running.")
            return
        raw = self.source_path.get().strip()
        source = Path(raw) if raw else Path()
        if not raw or not source.exists():
            messagebox.showwarning("Missing source", "Upload a source video first.")
            return
        if source.suffix.lower() not in VIDEO_EXTS:
            messagebox.showwarning("Not a video", "Multi face swap needs a video source.")
            return
        ok, preflight = self._fs_preflight(source)
        if not ok:
            self._fs_write_log(json.dumps(preflight, indent=2))
            return
        self.faces_dir = FACES_DIR / source.stem
        if self.faces_dir.exists():
            shutil.rmtree(self.faces_dir, ignore_errors=True)
        self.faces_dir.mkdir(parents=True, exist_ok=True)
        fs = self.settings.get("faceswap", {})
        command = self._fs_engine_base() + [
            "--mode", "detect",
            "--video", str(source),
            "--faces-dir", str(self.faces_dir),
            "--sample-frames", str(fs.get("detect_sample_frames", 36)),
            "--similarity", str(fs.get("similarity_threshold", 0.42)),
            "--det-size", str(fs.get("det_size", 640)),
            "--device", self.device_choice.get(),
        ]
        self.detected_faces = []
        self.face_assignments = {}
        self._fs_gallery_message("Detecting and grouping faces... (CPU, this can take a minute)")
        self._fs_write_log("Detecting faces:\n" + " ".join(command))
        self.fs_busy = True
        self._run_process_bg(command, self._fs_detect_done)

    def _fs_detect_done(self, code: int, tail: list[str]):
        self.fs_busy = False
        gallery_file = (self.faces_dir / "faces.json") if self.faces_dir else None
        if code != 0 or not gallery_file or not gallery_file.exists():
            self._fs_gallery_message("Face detection failed. See Job Log.")
            self._fs_write_log("Face detection failed.\n\n" + "\n".join(tail[-20:]))
            return
        data = json.loads(gallery_file.read_text(encoding="utf-8"))
        self.detected_faces = data.get("faces", [])
        if not self.detected_faces:
            self._fs_gallery_message("No faces found in this video.")
            self._fs_write_log("Detection finished: 0 faces.")
            return
        self._fs_write_log(
            f"Detected {len(self.detected_faces)} distinct face(s) from {data.get('frames_sampled')} sampled frames.\n"
            "Assign a reference to each face you want replaced, then Swap."
        )
        self._fs_render_gallery()

    def _fs_render_gallery(self):
        for child in self.fs_gallery_inner.winfo_children():
            child.destroy()
        for face in self.detected_faces:
            face_id = int(face["id"])
            row = tk.Frame(self.fs_gallery_inner, bg=CARD, highlightbackground=LINE, highlightthickness=1)
            row.pack(fill="x", pady=5, padx=4)

            crop_canvas = tk.Canvas(row, width=96, height=96, bg="#05090c", highlightbackground=LINE, highlightthickness=1)
            crop_canvas.pack(side="left", padx=10, pady=10)
            self._draw_thumb(crop_canvas, Path(face.get("crop", "")), 96, 96, f"face:{face_id}")

            info = tk.Frame(row, bg=CARD)
            info.pack(side="left", fill="both", expand=True, pady=10)
            tk.Label(info, text=f"Face {face_id + 1}", bg=CARD, fg=TEXT, anchor="w", font=("Segoe UI", 11, "bold")).pack(fill="x")
            tk.Label(
                info,
                text=f"seen in {face.get('appearances', 0)} sampled frame(s), frames {face.get('first_frame')}-{face.get('last_frame')}",
                bg=CARD, fg=MUTED, anchor="w", font=("Segoe UI", 8),
            ).pack(fill="x")
            assigned = self.face_assignments.get(face_id, "")
            status_color = ACCENT if assigned else MUTED
            status_text = f"replace with: {Path(assigned).name}" if assigned else "kept original (no reference assigned)"
            tk.Label(info, text=status_text, bg=CARD, fg=status_color, anchor="w", font=("Segoe UI", 9)).pack(fill="x", pady=(4, 0))

            ref_canvas = tk.Canvas(row, width=72, height=72, bg="#05090c", highlightbackground=LINE, highlightthickness=1)
            ref_canvas.pack(side="left", padx=8, pady=10)
            if assigned:
                self._draw_thumb(ref_canvas, Path(assigned), 72, 72, f"ref:{face_id}")
            else:
                ref_canvas.create_text(36, 36, text="+", fill=MUTED, font=("Segoe UI", 20))

            buttons = tk.Frame(row, bg=CARD)
            buttons.pack(side="right", padx=10, pady=8)
            self._button(buttons, "Upload Ref", lambda fid=face_id: self.fs_assign_reference(fid), primary=True).pack(fill="x", pady=2)
            self._button(buttons, "Training Match", lambda fid=face_id: self.fs_assign_training(fid)).pack(fill="x", pady=2)
            self._button(buttons, "Keep Original", lambda fid=face_id: self.fs_clear_assignment(fid)).pack(fill="x", pady=2)

    def _draw_thumb(self, canvas: tk.Canvas, path: Path, w: int, h: int, key: str):
        canvas.delete("all")
        preview = path
        if path.suffix.lower() in VIDEO_EXTS:
            preview = self._extract_video_preview(path) or path
        if Image and ImageTk and preview.exists() and preview.suffix.lower() in (IMAGE_EXTS | {".jpg", ".jpeg"}):
            try:
                img = Image.open(preview).convert("RGB")
                img.thumbnail((w - 6, h - 6))
                tk_img = ImageTk.PhotoImage(img)
                self.preview_images[key] = tk_img
                canvas.create_image(w // 2, h // 2, image=tk_img)
                return
            except Exception:
                pass
        canvas.create_text(w // 2, h // 2, text="no\npreview", fill=MUTED, font=("Segoe UI", 7), justify="center")

    def fs_assign_reference(self, face_id: int):
        path = filedialog.askopenfilename(
            title=f"Reference face for Face {face_id + 1}",
            filetypes=[("Media", "*.png *.jpg *.jpeg *.webp *.mp4 *.mov *.mkv *.webm *.avi *.mxf"), ("All files", "*.*")],
        )
        if not path:
            return
        copied = self._copy_upload(Path(path))
        self.face_assignments[face_id] = str(copied)
        self._fs_render_gallery()

    def fs_assign_training(self, face_id: int):
        root_text = self.training_root.get().strip() or self.settings["training"]["root"]
        try:
            index = scan_training_root(root_text)
        except Exception as exc:
            messagebox.showerror("Training scan failed", str(exc))
            return
        identities = [i for i in index.get("identities", []) if i["stats"]["images"] > 0]
        if not identities:
            messagebox.showwarning("No training data", f"No identities with images found in:\n{root_text}")
            return
        # Rank visually against the detected face crop when possible.
        face = next((f for f in self.detected_faces if int(f["id"]) == face_id), None)
        ranked = identities
        if face and Path(face.get("crop", "")).exists():
            try:
                visual = rank_visual_matches(Path(face["crop"]), index, limit=len(identities))
                if visual:
                    seen = {item["id"] for item in visual}
                    ranked = visual + [i for i in identities if i["id"] not in seen]
            except Exception:
                pass

        win = tk.Toplevel(self.root)
        win.title(f"Training match for Face {face_id + 1}")
        win.geometry("460x420")
        win.configure(bg=PANEL)
        tk.Label(win, text="Pick a training identity (best visual match first):", bg=PANEL, fg=TEXT,
                 font=("Segoe UI", 10, "bold")).pack(anchor="w", padx=14, pady=(14, 6))
        box = tk.Listbox(win, bg="#0b1014", fg=TEXT, selectbackground="#213f39", relief="flat")
        box.pack(fill="both", expand=True, padx=14)
        for item in ranked:
            score = item.get("_visual_score")
            suffix = f"  (visual {score})" if score is not None else ""
            box.insert("end", f"{item['display_name']} - {item['stats']['images']} img{suffix}")

        def choose():
            selection = box.curselection()
            if not selection:
                return
            identity = ranked[selection[0]]
            image_path = ""
            for asset in identity.get("assets", []):
                p = Path(asset.get("path", ""))
                if asset.get("kind") == "image" and p.exists():
                    image_path = str(p)
                    break
            if not image_path:
                messagebox.showwarning("No image", "That training folder has no usable image.")
                return
            self.face_assignments[face_id] = image_path
            win.destroy()
            self._fs_render_gallery()

        self._button(win, "Use Selected Identity", choose, primary=True).pack(fill="x", padx=14, pady=14)

    def fs_clear_assignment(self, face_id: int):
        self.face_assignments.pop(face_id, None)
        self._fs_render_gallery()

    def fs_swap(self, full: bool):
        if self.fs_busy:
            messagebox.showwarning("Busy", "A face job is already running.")
            return
        raw = self.source_path.get().strip()
        source = Path(raw) if raw else Path()
        if not raw or not source.exists():
            messagebox.showwarning("Missing source", "Upload a source video first.")
            return
        if not self.detected_faces or not self.faces_dir:
            messagebox.showwarning("Detect first", "Click Detect Faces first.")
            return
        if not self.face_assignments:
            messagebox.showwarning("No assignments", "Assign at least one reference to a detected face.")
            return
        ok, preflight = self._fs_preflight(source)
        if not ok:
            self._fs_write_log(json.dumps(preflight, indent=2))
            return
        out_dir = Path(self.output_dir.get())
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / ("lemurian2_multiswap_full.mp4" if full else "lemurian2_multiswap_sample.mp4")
        fs = self.settings.get("faceswap", {})
        assignments = {
            "video": str(source),
            "similarity": fs.get("similarity_threshold", 0.42),
            "assignments": [
                {"face_id": face_id, "reference": ref}
                for face_id, ref in sorted(self.face_assignments.items())
            ],
        }
        assignments_file = self.faces_dir / "assignments.json"
        assignments_file.write_text(json.dumps(assignments, indent=2), encoding="utf-8")
        mask_path = out_path.with_name(f"{out_path.stem}_facemask.mp4")
        command = self._fs_engine_base() + [
            "--mode", "swap",
            "--video", str(source),
            "--faces-dir", str(self.faces_dir),
            "--assignments", str(assignments_file),
            "--output", str(out_path),
            "--frame-output", str(out_path.with_suffix(".jpg")),
            "--mask-output", str(mask_path),
            "--max-frames", "0" if full else "80",
            "--det-size", str(fs.get("det_size", 640)),
            "--device", self.device_choice.get(),
        ]
        if self.keep_audio.get():
            command.append("--keep-audio")
        job = {
            "mode": "Multi Face Swap",
            "source": str(source),
            "assignments": assignments["assignments"],
            "output": str(out_path),
            "command": command,
            "preflight": preflight,
        }
        (out_dir / "lemurian2_multiswap_job.json").write_text(json.dumps(job, indent=2), encoding="utf-8")
        if out_path.exists():
            out_path.unlink()
        self._draw_empty(self.fs_output_canvas, "Multi face swap is running...")
        self._fs_write_log(f"Swapping {len(self.face_assignments)} face identit(ies)...\n" + " ".join(command))
        self.fs_busy = True
        self._run_process_bg(command, lambda code, tail: self._fs_swap_done(code, tail, out_path, mask_path))

    def _fs_swap_done(self, code: int, tail: list[str], out_path: Path, mask_path: Path | None = None):
        self.fs_busy = False
        report_file = out_path.with_suffix(".json")
        if code == 0 and out_path.exists():
            self.last_swap_output = out_path
            self.last_swap_mask = mask_path if mask_path and mask_path.exists() else None
            preview = out_path.with_suffix(".jpg")
            if preview.exists():
                self._draw_file_preview(self.fs_output_canvas, preview, out_path.name)
            summary = ""
            if report_file.exists():
                try:
                    report = json.loads(report_file.read_text(encoding="utf-8"))
                    per_face = ", ".join(
                        f"Face {int(k) + 1}: {v} swap(s)" for k, v in report.get("swaps_per_face", {}).items()
                    )
                    summary = (
                        f"Done: {out_path}\n"
                        f"Frames written: {report.get('frames_written')} | frames with swap: {report.get('frames_with_swap')}\n"
                        f"{per_face}\n"
                        f"Audio kept: {report.get('audio_remuxed')}"
                    )
                except Exception:
                    summary = f"Done: {out_path}"
            self._fs_write_log(summary or f"Done: {out_path}")
        else:
            self._draw_empty(self.fs_output_canvas, "Multi face swap failed. See Job Log.")
            self._fs_write_log("Swap failed.\n\n" + "\n".join(tail[-20:]))

    def fs_finalize_ltx(self):
        if self.render_process and self.render_process.poll() is None:
            messagebox.showwarning("Busy", "A render is already running.")
            return
        if not self.last_swap_output or not self.last_swap_output.exists():
            messagebox.showwarning("Swap first", "Run a face swap first. LTX finalize re-renders the swapped video.")
            return
        guide = self.last_swap_output
        mask = self.last_swap_mask if self.last_swap_mask and self.last_swap_mask.exists() else None
        out_dir = Path(self.output_dir.get())
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "lemurian2_faceswap_ltx_final.mp4"
        prompt = (
            "Re-render this exact scene faithfully. Keep every person, face identity, expression, pose, "
            "clothing, lighting, background, and camera exactly as shown in the conditioning video. "
            "Improve realism and blend the faces naturally with cinematic film quality."
        )
        command = self._build_ltx_repaint_command(guide, mask, out_path, prompt, None)
        ok, preflight = self._preflight_ltx_repaint(command, mask) if mask else self._preflight(command)
        job = {
            "mode": "Face Swap LTX Finalize",
            "guide_sent_to_ltx": str(guide),
            "face_mask": str(mask) if mask else "",
            "prompt": prompt,
            "output": str(out_path),
            "command": command,
            "preflight": preflight,
            "note": "Final output is generated by LTX; the swapped video is only used as internal conditioning.",
        }
        (out_dir / "lemurian2_faceswap_ltx_job.json").write_text(json.dumps(job, indent=2), encoding="utf-8")
        if not ok:
            self._fs_write_log("LTX preflight failed:\n" + json.dumps(preflight, indent=2))
            return
        self._draw_empty(self.fs_output_canvas, "LTX is re-rendering the swapped video...")
        self._fs_write_log(
            "LTX finalize running.\nGuide: " + str(guide) + ("\nMask: " + str(mask) if mask else "") +
            "\nOutput: " + str(out_path) + "\n\nThis loads the 22B model - it can take several minutes. Close other GPU apps."
        )
        self._run_command(command, out_path, label="LTX re-render running...", canvas=self.fs_output_canvas)

    # --------------------------------------------------------- recreate page

    def _build_recreate_page(self):
        page = tk.Frame(self.content, bg=BG)
        self.pages["Recreate"] = page

        left = tk.Frame(page, bg=PANEL, width=405, highlightbackground=LINE, highlightthickness=1)
        left.pack(side="left", fill="y")
        left.pack_propagate(False)
        center = tk.Frame(page, bg=BG)
        center.pack(side="left", fill="both", expand=True)
        right = tk.Frame(page, bg=PANEL, width=430, highlightbackground=LINE, highlightthickness=1)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)

        self._title(left, "Recreate").pack(anchor="w", padx=18, pady=(18, 6))
        tk.Label(
            left,
            text="Click the part to change, upload a reference, build the tracked guide + mask, then run the LTX AI repaint. 2.0 sends the GUIDE video and the reference image to LTX so it follows your reference instead of hallucinating.",
            bg=PANEL,
            fg=MUTED,
            anchor="w",
            justify="left",
            wraplength=340,
            font=("Segoe UI", 9),
        ).pack(fill="x", padx=18, pady=(0, 10))
        self._field(left, "Source video/image", self.source_path)
        row = tk.Frame(left, bg=PANEL)
        row.pack(fill="x", padx=18, pady=(4, 12))
        self._button(row, "Upload Source", self.choose_source, primary=True).pack(side="left", fill="x", expand=True, padx=(0, 4))
        self._button(row, "Load Test", self.load_test).pack(side="left", fill="x", expand=True, padx=(4, 0))

        self._title(left, "AI Repaint Prompt").pack(anchor="w", padx=18, pady=(2, 6))
        self.recreate_prompt_text = tk.Text(left, height=4, bg="#0b1014", fg=TEXT, insertbackground=TEXT, relief="flat", wrap="word")
        self.recreate_prompt_text.pack(fill="x", padx=18, pady=(0, 10))
        self.recreate_prompt_text.insert(
            "1.0",
            "Change only the selected masked part into the reference. Keep the original scene, lighting, clothing, motion, and camera.",
        )

        parts_frame = tk.Frame(left, bg=PANEL)
        parts_frame.pack(fill="both", expand=True, padx=18, pady=(0, 8))
        for key, label, hint in RECREATE_PARTS:
            self.recreate_checks[key] = tk.BooleanVar(value=False)
            self.recreate_refs[key] = tk.StringVar(value="")
            self._recreate_part_row(parts_frame, key, label, hint).pack(fill="x", pady=4)

        self._button(left, "1. Build Recreate Guide + Mask", self.run_recreate, primary=True).pack(fill="x", padx=18, pady=(8, 6))
        self._button(left, "2. Generate AI Repaint (LTX)", self.run_recreate_ltx, primary=True).pack(fill="x", padx=18, pady=(0, 16))

        top = tk.Frame(center, bg=BG)
        top.pack(fill="both", expand=True, padx=16, pady=16)
        self.recreate_source_canvas = self._preview_box(top, "PREVIEW ORIGINAL")
        self.recreate_output_canvas = self._preview_box(top, "TRACKING GUIDE / AI OUTPUT")
        self._draw_empty(self.recreate_output_canvas, "No guide built yet")
        self.recreate_log = tk.Text(center, height=9, bg="#0b1014", fg=TEXT, relief="flat", wrap="word")
        self.recreate_log.pack(fill="x", padx=24, pady=(0, 18))

        self._title(right, "Change Into This").pack(anchor="w", padx=18, pady=(18, 8))
        tk.Label(
            right,
            text="References appear here. Head/Face runs real identity swap or Luna 360 guide; the LTX repaint now receives both guide video and reference image.",
            bg=PANEL,
            fg=MUTED,
            anchor="w",
            justify="left",
            wraplength=360,
            font=("Segoe UI", 9),
        ).pack(fill="x", padx=18, pady=(0, 8))
        thumb_area = tk.Frame(right, bg=PANEL)
        thumb_area.pack(fill="both", expand=True, padx=18, pady=(0, 18))
        for key, label, _hint in RECREATE_PARTS:
            tk.Label(thumb_area, text=label, bg=PANEL, fg=TEXT, anchor="w", font=("Segoe UI", 9, "bold")).pack(fill="x", pady=(8, 3))
            row = tk.Frame(thumb_area, bg=PANEL)
            row.pack(fill="x")
            canvas = tk.Canvas(row, height=78, width=92, bg="#0b1014", highlightbackground=LINE, highlightthickness=1, bd=0)
            canvas.pack(side="left")
            self.recreate_thumb_canvases[key] = canvas
            canvas.create_rectangle(4, 4, 88, 74, outline=LINE, fill="#05090c")
            canvas.create_text(46, 39, text="+", fill=MUTED, font=("Segoe UI", 22))
            self._button(row, "Add / Change", lambda part=key: self.choose_recreate_reference(part)).pack(side="left", fill="x", expand=True, padx=(8, 0))

    def _recreate_part_row(self, parent: tk.Frame, key: str, label: str, hint: str) -> tk.Frame:
        row = tk.Frame(parent, bg=CARD, highlightbackground=LINE, highlightthickness=1)
        check = tk.Checkbutton(
            row,
            variable=self.recreate_checks[key],
            bg=CARD,
            fg=TEXT,
            selectcolor="#0b1014",
            activebackground=CARD,
            activeforeground=TEXT,
        )
        check.pack(side="left", padx=(8, 4), pady=8)
        text = tk.Frame(row, bg=CARD)
        text.pack(side="left", fill="x", expand=True, pady=8)
        tk.Label(text, text=label, bg=CARD, fg=TEXT, anchor="w", font=("Segoe UI", 10, "bold")).pack(fill="x")
        tk.Label(text, text=hint, bg=CARD, fg=MUTED, anchor="w", font=("Segoe UI", 8), wraplength=210).pack(fill="x")
        self._button(row, "Upload", lambda part=key: self.choose_recreate_reference(part)).pack(side="right", padx=8, pady=8)
        return row

    def choose_recreate_reference(self, part: str):
        path = filedialog.askopenfilename(
            title=f"Choose {part.replace('_', ' ')} reference",
            filetypes=[("Media", "*.png *.jpg *.jpeg *.webp *.mp4 *.mov *.mkv *.webm *.avi *.mxf"), ("All files", "*.*")],
        )
        if not path:
            return
        copied = self._copy_upload(Path(path))
        self.recreate_refs[part].set(str(copied))
        self.recreate_checks[part].set(True)
        self._draw_recreate_thumb(part, copied)
        self._write_recreate_log(f"{part.replace('_', ' ').title()} reference loaded:\n{copied}")

    def run_recreate(self):
        source_raw = self.source_path.get().strip()
        source = Path(source_raw) if source_raw else Path()
        if not source_raw or not source.exists():
            messagebox.showwarning("Missing source", "Upload a source video/image first.")
            return
        selected = [key for key, _label, _hint in RECREATE_PARTS if self.recreate_checks[key].get()]
        if not selected:
            messagebox.showwarning("No recreate parts", "Select at least one part to recreate.")
            return
        refs = {
            key: self.recreate_refs[key].get().strip()
            for key in selected
            if self.recreate_refs[key].get().strip()
        }
        out_dir = Path(self.output_dir.get())
        out_dir.mkdir(parents=True, exist_ok=True)
        output = out_dir / "lemurian2_recreate_guide.mp4"
        job = {
            "mode": "Recreate",
            "source": str(source),
            "selected_parts": selected,
            "references": refs,
            "training_data": {"enabled": bool(self.use_training.get()), "root": self.training_root.get()},
            "output": str(output),
        }
        (out_dir / "lemurian2_recreate_job.json").write_text(json.dumps(job, indent=2), encoding="utf-8")

        if "head_face" in selected:
            ref = Path(refs.get("head_face", ""))
            if (not ref.exists()) and self.use_training.get():
                training_ref = self._recreate_training_reference("head_face")
                if training_ref:
                    ref = training_ref
                    refs["head_face"] = str(ref)
            if not ref.exists():
                messagebox.showwarning(
                    "Missing Head / Face reference",
                    "Upload a Head / Face reference, or type a prompt that matches a Luna training folder.",
                )
                return
            command = self._build_head_object_command(source, ref, output, sample=True)
            ok, preflight = self._preflight_head_object(command, ref)
            if not ok:
                self._draw_empty(self.recreate_output_canvas, "No guide. Head tracking preflight failed.")
                self._write_recreate_log(json.dumps(preflight, indent=2))
                return
            self._run_command(command, output, label="Building tracking guide and mask...", canvas=self.recreate_output_canvas)
            mode_note = "Luna 360 training folder" if ref.is_dir() else "uploaded reference image"
            self._write_recreate_log(
                f"Building guide/mask using {mode_note}:\n{ref}\n\n"
                "Step 2 (LTX AI repaint) turns this guide into a real render."
            )
            return

        self._draw_empty(self.recreate_output_canvas, "Selected parts need a tracking/mask builder next.")
        self._write_recreate_log("Recreate job saved, but only Head / Face has a guide builder so far.")

    def run_recreate_ltx(self):
        source_raw = self.source_path.get().strip()
        source = Path(source_raw) if source_raw else Path()
        if not source_raw or not source.exists():
            messagebox.showwarning("Missing source", "Upload a source video/image first.")
            return
        out_dir = Path(self.output_dir.get())
        guide_output = out_dir / "lemurian2_recreate_guide.mp4"
        mask_output = out_dir / "lemurian2_recreate_guide_mask.mp4"
        if not guide_output.exists() or not mask_output.exists():
            messagebox.showwarning(
                "Missing Recreate guide",
                "Click Build Recreate Guide + Mask first. LTX repaint needs the guide video and tracked mask.",
            )
            return
        reference_image = self._recreate_reference_image()
        out_path = out_dir / "lemurian2_recreate_ltx_ai.mp4"
        prompt = self._recreate_prompt()
        # head_object_recreate writes white-on-target masks; LTX attention masks
        # are the opposite (white = follow guide). Remap before sending.
        attention_mask = mask_output.with_name(f"{mask_output.stem}_attention.mp4")
        if not self._remap_attention_mask(mask_output, attention_mask):
            attention_mask = None
        command = self._build_ltx_repaint_command(guide_output, attention_mask, out_path, prompt, reference_image)
        ok, preflight = self._preflight_ltx_repaint(command, attention_mask or mask_output)
        job = {
            "mode": "Recreate LTX AI Repaint",
            "source": str(source),
            "guide_sent_to_ltx": str(guide_output),
            "mask": str(mask_output),
            "reference_image": str(reference_image) if reference_image else "",
            "prompt": prompt,
            "output": str(out_path),
            "command": command,
            "preflight": preflight,
            "note": "LTX is conditioned on the pasted guide video + mask + reference image (2.0 fix, no more prompt-only hallucination).",
        }
        (out_dir / "lemurian2_recreate_ltx_job.json").write_text(json.dumps(job, indent=2), encoding="utf-8")
        if not ok:
            self._draw_empty(self.recreate_output_canvas, "No AI output. LTX preflight failed.")
            self._write_recreate_log(json.dumps(job, indent=2))
            return
        self._run_command(command, out_path, label="LTX AI repaint is generating...", canvas=self.recreate_output_canvas)
        self._write_recreate_log(
            "Running real LTX AI repaint: guide video conditioning + tracked mask + reference image + Gemma + IC-LoRA.\n"
            "If this fails during transformer load, raise the Windows pagefile."
        )

    def _remap_attention_mask(self, src: Path, dst: Path) -> bool:
        if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
            return True
        script = (
            "import cv2,sys\n"
            "cap=cv2.VideoCapture(sys.argv[1])\n"
            "fps=cap.get(cv2.CAP_PROP_FPS) or 24.0\n"
            "w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))\n"
            "out=cv2.VideoWriter(sys.argv[2], cv2.VideoWriter_fourcc(*'mp4v'), fps, (w,h))\n"
            "while True:\n"
            "    ok,f=cap.read()\n"
            "    if not ok: break\n"
            "    out.write(255 - (f*0.65).astype('uint8'))\n"
            "out.release(); cap.release()\n"
        )
        try:
            result = subprocess.run(
                [str(LTX_PYTHON), "-c", script, str(src), str(dst)],
                capture_output=True, text=True, timeout=300,
            )
            return result.returncode == 0 and dst.exists()
        except Exception:
            return False

    def _recreate_reference_image(self) -> Path | None:
        for key, _label, _hint in RECREATE_PARTS:
            if not self.recreate_checks[key].get():
                continue
            raw = self.recreate_refs[key].get().strip()
            if not raw:
                continue
            path = Path(raw)
            if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
                return path
            if path.is_dir():
                for view in sorted(path.glob("*_view*_render.png")):
                    return view
        return None

    def _recreate_prompt(self) -> str:
        text = ""
        if self.recreate_prompt_text is not None:
            text = self.recreate_prompt_text.get("1.0", "end").strip()
        if not text and hasattr(self, "prompt"):
            text = self.prompt.get("1.0", "end").strip()
        if not text:
            text = "Change only the selected masked part into the reference. Keep the original scene, lighting, clothing, motion, and camera."
        if self.use_training.get() and self.training_match:
            name = self.training_match.get("display_name") or self.training_match.get("id") or ""
            seed = self.training_match.get("prompt_seed") or ""
            if name or seed:
                text = f"{text}\nUse matched Lemurian training data for visual consistency: {name}; {seed}."
        return text

    def _recreate_training_reference(self, part: str) -> Path | None:
        prompt = self.prompt.get("1.0", "end").strip() if hasattr(self, "prompt") else ""
        selected_terms = part.replace("_", " ")
        root_text = self.training_root.get().strip() or self.settings["training"]["root"]
        try:
            index = scan_training_root(root_text)
            matches = rank_training_matches(f"{prompt} {selected_terms}", "", index, limit=8)
        except Exception:
            matches = []
        candidates = matches
        if self.training_match and self.training_match not in candidates:
            candidates.insert(0, self.training_match)
        for match in candidates:
            folder = Path(match.get("path", ""))
            if folder.exists() and any(folder.glob("*_view*_render.png")):
                return folder
        return None

    def _refresh_recreate_source(self):
        if not hasattr(self, "recreate_source_canvas"):
            return
        raw = self.source_path.get().strip()
        path = Path(raw) if raw else Path()
        if raw and path.exists():
            self._draw_file_preview(self.recreate_source_canvas, path, path.name)
        else:
            self._draw_empty(self.recreate_source_canvas, "Upload source video/image")

    def _draw_recreate_thumb(self, part: str, path: Path):
        canvas = self.recreate_thumb_canvases.get(part)
        if not canvas:
            return
        self._draw_thumb(canvas, path, 92, 78, f"recreate:{part}")

    def _write_recreate_log(self, text: str):
        if not hasattr(self, "recreate_log"):
            return
        self.recreate_log.delete("1.0", "end")
        self.recreate_log.insert("1.0", text)

    # ------------------------------------------------------------ ltx render

    def render(self, full: bool = False):
        if self.render_process and self.render_process.poll() is None:
            messagebox.showwarning("Render running", "A render is already running.")
            return
        source_raw = self.source_path.get().strip()
        source = Path(source_raw) if source_raw else Path()
        if self.mode.get() != "Prompt to Video" and (not source_raw or not source.exists()):
            messagebox.showwarning("Missing source", "Upload a source video/image first.")
            return
        out_dir = Path(self.output_dir.get())
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / ("lemurian2_full_render.mp4" if full else "lemurian2_sample_preview.mp4")
        prompt = self.prompt.get("1.0", "end").strip()
        preview_ref = self._selected_reference()
        explicit_ref = self._explicit_reference()
        command_ref = self._reference_sent_to_ltx(explicit_ref, preview_ref)
        ltx_prompt = self._prompt_with_visual_hints(prompt, explicit_ref, preview_ref)
        command = self._build_ltx_command(source, command_ref, out_path, ltx_prompt, sample=not full)
        ok, preflight = self._preflight(command)
        job = {
            "mode": self.mode.get(),
            "prompt": prompt,
            "ltx_prompt": ltx_prompt,
            "source": str(source),
            "reference_preview": str(preview_ref) if preview_ref else "",
            "reference_sent_to_ltx": str(command_ref) if command_ref else "",
            "use_training_data": bool(self.use_training.get()),
            "training_match": self.training_match,
            "visual_match": self.visual_match,
            "output": str(out_path),
            "command": command,
            "preflight": preflight,
        }
        (out_dir / "lemurian2_studio_job.json").write_text(json.dumps(job, indent=2), encoding="utf-8")
        if not ok:
            log_path = out_path.with_suffix(".log")
            log_path.write_text(json.dumps({"status": "preflight_failed", **job}, indent=2), encoding="utf-8")
            self._draw_empty(self.output_canvas, "No real output. Preflight failed.")
            self._write_job({"status": "preflight_failed", "log": str(log_path), **preflight})
            return
        if out_path.exists():
            out_path.unlink()
        self._run_command(command, out_path)

    def _build_ltx_command(self, source: Path, reference: Path | None, output: Path, prompt: str, sample: bool) -> list[str]:
        model_root = Path(self.settings["ltx"]["model_path"])
        if not (model_root / self.settings["ltx"]["checkpoint"]).exists() and (model_root / "LTX-2.3").exists():
            model_root = model_root / "LTX-2.3"
        checkpoint = model_root / self.settings["ltx"]["checkpoint"]
        upsampler = model_root / "ltx-2.3-spatial-upscaler-x2-1.1.safetensors"
        gemma = self._resolve_gemma_root()
        lora = self._resolve_video_lora()
        width = 640 if sample else 768
        height = 384 if sample else 512
        frames = 9 if sample else 33
        mode = self.mode.get()
        has_source = bool(str(source).strip()) and source.exists() and str(source) != "."
        is_video = has_source and source.suffix.lower() in VIDEO_EXTS
        is_prompt_to_video = mode == "Prompt to Video"
        module = "ltx_pipelines.ic_lora" if is_video and not is_prompt_to_video else "ltx_pipelines.distilled"
        cmd = [
            str(LTX_PYTHON), "-m", module,
            "--distilled-checkpoint-path", str(checkpoint),
            "--spatial-upsampler-path", str(upsampler),
            "--gemma-root", str(gemma),
            "--prompt", prompt,
            "--output-path", str(output),
            "--height", str(_align_up(height, 64)),
            "--width", str(_align_up(width, 64)),
            "--num-frames", str(_align_frames(frames)),
            "--offload", "disk",
            "--max-batch-size", "1",
        ]
        if reference and reference.exists() and reference.suffix.lower() in IMAGE_EXTS:
            if is_prompt_to_video:
                cmd.extend(["--image", str(reference), "1", "0.35"])
            else:
                cmd.extend(["--image", str(reference), "0", "0.75"])
        if is_video and not is_prompt_to_video:
            cmd.extend(["--lora", str(lora), "0.9", "--video-conditioning", str(source), "0.55", "--skip-stage-2"])
        elif has_source and source.suffix.lower() in IMAGE_EXTS:
            cmd.extend(["--image", str(source), "0", "0.75"])
        return cmd

    def _build_ltx_repaint_command(self, guide: Path, mask: Path | None, output: Path, prompt: str, reference_image: Path | None) -> list[str]:
        model_root = Path(self.settings["ltx"]["model_path"])
        if not (model_root / self.settings["ltx"]["checkpoint"]).exists() and (model_root / "LTX-2.3").exists():
            model_root = model_root / "LTX-2.3"
        checkpoint = model_root / self.settings["ltx"]["checkpoint"]
        upsampler = model_root / "ltx-2.3-spatial-upscaler-x2-1.1.safetensors"
        gemma = self._resolve_gemma_root()
        lora = self._resolve_video_lora()
        cmd = [
            str(LTX_PYTHON), "-m", "ltx_pipelines.ic_lora",
            "--distilled-checkpoint-path", str(checkpoint),
            "--spatial-upsampler-path", str(upsampler),
            "--gemma-root", str(gemma),
            "--prompt", prompt,
            "--output-path", str(output),
            "--height", "384",
            "--width", "640",
            "--num-frames", "9",
            "--offload", "disk",
            "--max-batch-size", "1",
            "--lora", str(lora), "1.0",
            # 2.0 fix: condition on the GUIDE video (reference already pasted and
            # tracked) instead of the raw source, so LTX refines the guide into a
            # clean render instead of imagining the replacement from text alone.
            "--video-conditioning", str(guide), "0.9",
            "--skip-stage-2",
        ]
        if mask and mask.exists():
            cmd.extend(["--conditioning-attention-mask", str(mask), "1.0"])
        if reference_image and reference_image.exists():
            cmd.extend(["--image", str(reference_image), "0", "0.6"])
        return cmd

    def _build_head_object_command(self, source: Path, reference: Path, output: Path, sample: bool) -> list[str]:
        script = PACKAGE_DIR / "head_object_recreate.py"
        frame_output = output.with_suffix(".jpg")
        mask_output = output.with_name(f"{output.stem}_mask.mp4")
        mask_frame = output.with_name(f"{output.stem}_mask.jpg")
        max_frames = "80" if sample else "0"
        return [
            str(LTX_PYTHON),
            str(script),
            "--video", str(source),
            "--reference", str(reference),
            "--output", str(output),
            "--frame-output", str(frame_output),
            "--mask-output", str(mask_output),
            "--guide-frame-output", str(mask_frame),
            "--model-root", str(INSIGHTFACE_DIR),
            "--max-frames", max_frames,
            "--scale", "2.55",
            "--y-offset", "-0.06",
            "--angle-offset", "295",
            "--yaw-range", "70",
        ]

    def _resolve_video_lora(self) -> Path:
        lora_root = Path(self.settings["ltx"].get("lora_path") or (LTX_ROOT / "models" / "ltx" / "loras"))
        candidates = [
            lora_root / "motion-track-control" / "ltx-2.3-22b-ic-lora-motion-track-control-ref0.5.safetensors",
            lora_root / "union-control" / "ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors",
        ]
        for candidate in candidates:
            if candidate.exists():
                return candidate
        return candidates[0]

    def _resolve_gemma_root(self) -> Path:
        configured = Path(self.settings["ltx"].get("gemma_path") or "")
        candidates = [
            configured,
            LTX_ROOT / "models" / "gemma" / "gemma-3-12b-ltx",
            LTX_ROOT / "models" / "gemma" / "gemma-3",
        ]
        for candidate in candidates:
            if candidate and _gemma_config(candidate) == {"num_hidden_layers": 48, "hidden_size": 3840}:
                if configured != candidate:
                    self.settings["ltx"]["gemma_path"] = str(candidate)
                    save_settings(self.settings)
                return candidate
        return configured

    def _preflight(self, command: list[str]) -> tuple[bool, dict]:
        def after(flag: str) -> str:
            try:
                return command[command.index(flag) + 1]
            except (ValueError, IndexError):
                return ""
        gemma = Path(after("--gemma-root"))
        actual = _gemma_config(gemma)
        expected = {"num_hidden_layers": 48, "hidden_size": 3840}
        lora = Path(after("--lora")) if "--lora" in command else None
        checks = {
            "python_ok": Path(command[0]).exists(),
            "checkpoint_ok": Path(after("--distilled-checkpoint-path")).exists(),
            "spatial_upscaler_ok": Path(after("--spatial-upsampler-path")).exists(),
            "gemma_ok": actual == expected,
            "lora_ok": True if lora is None else lora.exists(),
        }
        result = {
            **checks,
            "gemma_root": str(gemma),
            "gemma_expected": expected,
            "gemma_actual": actual,
            "message": "ready" if all(checks.values()) else "Wrong Gemma text encoder for this LTX build, or missing LTX model file.",
        }
        return all(checks.values()), result

    def _preflight_head_object(self, command: list[str], reference: Path) -> tuple[bool, dict]:
        def after(flag: str) -> str:
            try:
                return command[command.index(flag) + 1]
            except (ValueError, IndexError):
                return ""
        detector = INSIGHTFACE_DIR / "models" / "buffalo_l" / "det_10g.onnx"
        checks = {
            "python_ok": Path(command[0]).exists(),
            "script_ok": Path(command[1]).exists(),
            "source_ok": Path(after("--video")).exists(),
            "reference_ok": reference.exists(),
            "luna_views_ok": True if reference.is_file() else any(reference.glob("*_view*_render.png")),
            "detector_ok": detector.exists(),
        }
        result = {
            **checks,
            "reference": str(reference),
            "message": "ready" if all(checks.values()) else "Missing head replacement script, detector, source video, reference image, or Luna 360 render views.",
        }
        return all(checks.values()), result

    def _preflight_ltx_repaint(self, command: list[str], mask: Path) -> tuple[bool, dict]:
        def after(flag: str) -> str:
            try:
                return command[command.index(flag) + 1]
            except (ValueError, IndexError):
                return ""
        gemma = Path(after("--gemma-root"))
        expected = {"num_hidden_layers": 48, "hidden_size": 3840}
        actual = _gemma_config(gemma)
        lora = Path(after("--lora")) if "--lora" in command else Path()
        checks = {
            "python_ok": Path(command[0]).exists(),
            "checkpoint_ok": Path(after("--distilled-checkpoint-path")).exists(),
            "spatial_upscaler_ok": Path(after("--spatial-upsampler-path")).exists(),
            "gemma_ok": actual == expected,
            "lora_ok": lora.exists(),
            "guide_ok": Path(after("--video-conditioning")).exists(),
            "mask_ok": mask.exists(),
        }
        result = {
            **checks,
            "gemma_root": str(gemma),
            "gemma_expected": expected,
            "gemma_actual": actual,
            "mask": str(mask),
            "message": "ready" if all(checks.values()) else "Missing LTX model, correct Gemma, LoRA, guide video, or tracked mask.",
        }
        return all(checks.values()), result

    # -------------------------------------------------------- shared helpers

    def choose_source(self):
        path = filedialog.askopenfilename(
            title="Choose source media",
            filetypes=[("Media", "*.mp4 *.mov *.mkv *.webm *.avi *.mxf *.png *.jpg *.jpeg *.webp *.tif *.tiff *.exr"), ("All files", "*.*")],
        )
        if path:
            self.source_path.set(str(self._copy_upload(Path(path))))
            self._refresh_all()

    def choose_reference(self):
        path = filedialog.askopenfilename(
            title="Choose reference image/video",
            filetypes=[("Media", "*.png *.jpg *.jpeg *.webp *.mp4 *.mov *.mkv *.webm *.avi *.mxf"), ("All files", "*.*")],
        )
        if path:
            self._set_reference(str(self._copy_upload(Path(path))))

    def load_test(self):
        test = LTX_ROOT / "Test" / "end.mp4"
        if not test.exists():
            messagebox.showwarning("Missing test", str(test))
            return
        self.source_path.set(str(test))
        self._refresh_all()

    def choose_output(self):
        path = filedialog.askdirectory(initialdir=self.output_dir.get())
        if path:
            self.output_dir.set(path)

    def choose_training_root(self):
        path = filedialog.askdirectory(initialdir=self.training_root.get())
        if path:
            self.training_root.set(path)
            self.settings["training"]["root"] = path
            history = self.settings["training"].setdefault("root_history", [])
            if path not in history:
                history.insert(0, path)
            save_settings(self.settings)
            try:
                scan_training_root(path, force=True)
            except Exception:
                pass
            self._refresh_training()

    def _run_process_bg(self, command: list[str], on_done):
        def worker():
            tail = []
            code = -1
            try:
                self.render_process = subprocess.Popen(
                    command,
                    cwd=str(LTX_RUNTIME_DIR),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
                assert self.render_process.stdout is not None
                for line in self.render_process.stdout:
                    tail.append(line.rstrip())
                    tail[:] = tail[-40:]
                code = self.render_process.wait()
            except Exception as exc:
                tail.append(str(exc))
            self.root.after(0, lambda: on_done(code, tail))

        threading.Thread(target=worker, daemon=True).start()

    def _run_command(self, command: list[str], output: Path, label: str = "LTX is generating...", canvas: tk.Canvas | None = None):
        target_canvas = canvas or self.output_canvas
        log_path = output.with_suffix(".log")
        self._write_job({"status": "running", "output": str(output), "log": str(log_path), "command": command})
        self._draw_empty(target_canvas, label)

        def worker():
            tail = []
            code = -1
            try:
                env = os.environ.copy()
                env.setdefault("LTX_LORA_FUSE_DEVICE", "cpu")
                env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
                with log_path.open("w", encoding="utf-8", errors="replace") as log:
                    log.write(" ".join(command) + "\n\n")
                    self.render_process = subprocess.Popen(
                        command,
                        cwd=str(LTX_RUNTIME_DIR),
                        env=env,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                    )
                    assert self.render_process.stdout is not None
                    for line in self.render_process.stdout:
                        log.write(line)
                        log.flush()
                        tail.append(line.rstrip())
                        tail[:] = tail[-20:]
                    code = self.render_process.wait()
            except Exception as exc:
                tail.append(str(exc))
            self.root.after(0, lambda: self._finish_render(code, output, log_path, tail, target_canvas))

        threading.Thread(target=worker, daemon=True).start()

    def _finish_render(self, code: int, output: Path, log_path: Path, tail: list[str], canvas: tk.Canvas | None = None):
        target_canvas = canvas or self.output_canvas
        if code == 0 and output.exists():
            frame = self._extract_video_preview(output)
            if frame:
                self._draw_file_preview(target_canvas, frame, output.name)
            self._write_job({"status": "generated", "output": str(output), "log": str(log_path)})
            if target_canvas is getattr(self, "recreate_output_canvas", None):
                self._write_recreate_log(f"Done:\n{output}\nPreview frame:\n{frame}")
        else:
            summary = self._failure_summary(tail)
            self._draw_empty(target_canvas, summary)
            self._write_job({
                "status": "failed",
                "exit_code": code,
                "output": str(output),
                "log": str(log_path),
                "failure_summary": summary,
                "last_log_lines": tail,
            })
            if target_canvas is getattr(self, "recreate_output_canvas", None):
                self._write_recreate_log("Recreate render failed.\n" + summary + "\n\n" + "\n".join(tail[-12:]))

    def _failure_summary(self, tail: list[str]) -> str:
        joined = "\n".join(tail[-20:]).lower()
        if "paging file is too small" in joined or "os error 1455" in joined:
            return "LTX 22B could not load: Windows pagefile/virtual memory is too small."
        if "cuda out of memory" in joined or "outofmemoryerror" in joined:
            return "LTX ran out of GPU memory. Try sample mode, lower resolution, or offload."
        if "wrong gemma" in joined or "hidden_size" in joined or "num_hidden_layers" in joined:
            return "Wrong Gemma text encoder for this LTX build."
        return "No real output. LTX render failed. Check the log shown in Preflight / Job."

    def stop_render(self):
        if self.render_process and self.render_process.poll() is None:
            self.render_process.kill()
            self.fs_busy = False
            self._write_job({"status": "stopped"})

    def _selected_reference(self) -> Path | None:
        explicit = self._explicit_reference()
        if explicit:
            return explicit
        if self.use_training.get() and self.training_match:
            for asset in self.training_match.get("assets", []):
                path = Path(asset.get("path", ""))
                if asset.get("kind") == "image" and path.exists():
                    return path
        return None

    def _explicit_reference(self) -> Path | None:
        raw = self.reference_path.get().strip()
        explicit = Path(raw) if raw else None
        if explicit and explicit.exists():
            return explicit
        return None

    def _reference_sent_to_ltx(self, explicit_ref: Path | None, preview_ref: Path | None) -> Path | None:
        mode = self.mode.get()
        if explicit_ref:
            return explicit_ref
        if mode in {"Prompt to Video", "Video to Video"}:
            return None
        return preview_ref

    def _prompt_with_visual_hints(self, prompt: str, explicit_ref: Path | None, preview_ref: Path | None) -> str:
        hints = []
        if explicit_ref:
            hints.append(
                f"Use the uploaded reference as a visual concept and identity/style guide only; do not copy its background or framing: {explicit_ref.stem}."
            )
        if self.use_training.get() and self.visual_match:
            name = self.visual_match.get("display_name") or self.visual_match.get("id") or ""
            asset = Path(self.visual_match.get("_visual_asset", "")).stem
            score = self.visual_match.get("_visual_score")
            hint = ", ".join(part for part in (name, asset, f"visual score {score}" if score else "") if part)
            if hint:
                hints.append(
                    "Lemurian training memory matched an uploaded reference. Use this only for identity/appearance consistency, "
                    f"not as a pasted layer: {hint}."
                )
        if self.use_training.get() and self.training_match:
            name = self.training_match.get("display_name") or self.training_match.get("id") or ""
            seed = self.training_match.get("prompt_seed") or ""
            tags = ", ".join(self.training_match.get("style_tags", [])[:8])
            folder = Path(self.training_match.get("path", "")).name
            hint_parts = [part for part in (name, seed, tags) if part]
            if hint_parts:
                hints.append(
                    "Lemurian training memory matched the prompt. Generate a new AI result using this concept for consistency, "
                    f"not a sticker or direct copy. Match: {'; '.join(hint_parts)}. Training folder: {folder}."
                )
        if not hints:
            return prompt
        return f"{prompt}\n" + "\n".join(hints)

    def _refresh_all(self):
        self._draw_source()
        self._refresh_training()
        self._fs_refresh_source()

    def _schedule_training_refresh(self):
        if self._training_refresh_job:
            self.root.after_cancel(self._training_refresh_job)
        self._training_refresh_job = self.root.after(450, self._refresh_training)

    def _refresh_training(self):
        self._training_refresh_job = None
        prompt = self.prompt.get("1.0", "end").strip() if hasattr(self, "prompt") else ""
        raw_source = self.source_path.get().strip()
        source_name = Path(raw_source).name if raw_source else ""
        if not prompt:
            self.training_match = None
            root_text = self.training_root.get().strip() or self.settings["training"]["root"]
            if not self._explicit_reference():
                self.visual_match = None
                self.visual_matches = []
                self._draw_empty(self.ref_canvas, "Upload reference or type a prompt to search training data")
                self._write_training(f"Root: {root_text}\nWaiting for prompt or reference.")
                return
            try:
                index = scan_training_root(root_text)
                visual_matches = self._rank_reference_visual_matches(index)
            except Exception:
                visual_matches = []
            self.visual_matches = visual_matches if self.use_training.get() else []
            self.visual_match = self.visual_matches[0] if self.visual_matches else None
            if self.visual_match:
                lines = [f"Root: {root_text}", "Top visual matches from uploaded reference:"]
                for item in self.visual_matches[:5]:
                    s = item["stats"]
                    lines.append(f"- {item['display_name']} | {s['images']} img | visual {item.get('_visual_score')}")
                self._show_training_reference()
                self._write_training("\n".join(lines))
            else:
                self._draw_empty(self.ref_canvas, "Upload reference or type a prompt to search training data")
                self._write_training(f"Root: {root_text}\nWaiting for prompt.")
            return
        try:
            current_root = self.training_root.get().strip() or self.settings["training"]["root"]
            self.settings["training"]["root"] = current_root
            index = scan_training_root(current_root)
            matches = rank_training_matches(prompt, source_name, index)
            visual_index = dict(index)
            if matches:
                visual_index["identities"] = matches[:12]
            visual_matches = self._rank_reference_visual_matches(visual_index)
        except Exception as exc:
            self.training_match = None
            self.visual_match = None
            self.visual_matches = []
            self._write_training(f"Training scan failed:\n{exc}")
            return
        self.visual_matches = visual_matches if self.use_training.get() else []
        self.visual_match = self.visual_matches[0] if self.visual_matches else None
        self.training_match = (self.visual_match or matches[0]) if matches and self.use_training.get() else None
        lines = [
            f"Root: {index.get('root')}",
            f"Indexed folders: {index.get('identity_count', 0)}",
            "Training data role: prompt memory + visual consistency. It is not pasted as a layer.",
        ]
        if self.use_training.get() and self.visual_matches:
            lines.append("Top visual matches inside prompt candidates:")
            for item in self.visual_matches[:5]:
                s = item["stats"]
                lines.append(f"- {item['display_name']} | {s['images']} img | visual {item.get('_visual_score')}")
        if self.use_training.get() and matches:
            lines.append("Top prompt matches:")
            for item in matches[:5]:
                s = item["stats"]
                lines.append(f"- {item['display_name']} | {s['images']} img | score {item.get('_score')}")
            lines.append("Matched training data will be injected into the LTX prompt automatically.")
            self._show_training_reference()
        elif not self.use_training.get():
            lines.append("Training data disabled.")
        else:
            lines.append("No training match. LTX will use prompt/reference only.")
        self._write_training("\n".join(lines))

    def _rank_reference_visual_matches(self, index: dict) -> list[dict]:
        ref = self._explicit_reference()
        if not ref or ref.suffix.lower() not in IMAGE_EXTS:
            self._visual_cache_key = ""
            return []
        try:
            cache_key = f"{ref}|{ref.stat().st_mtime_ns}|{index.get('root')}|{index.get('identity_count')}"
        except OSError:
            return []
        if cache_key == self._visual_cache_key:
            return self.visual_matches
        self._visual_cache_key = cache_key
        return rank_visual_matches(ref, index, limit=6)

    def _show_training_reference(self):
        raw = self.reference_path.get().strip()
        explicit = Path(raw) if raw else None
        visual_asset = Path(self.visual_match.get("_visual_asset", "")) if self.visual_match else None
        ref = visual_asset if visual_asset and visual_asset.exists() else None
        if ref is None:
            ref = explicit if explicit and explicit.exists() else None
        if ref is None and self.training_match:
            for asset in self.training_match.get("assets", []):
                path = Path(asset.get("path", ""))
                if asset.get("kind") == "image" and path.exists():
                    ref = path
                    break
        if ref:
            label = "uploaded reference"
            if self.visual_match:
                label = f"visual match: {self.visual_match.get('display_name', '')}"
            elif not self._explicit_reference():
                label = "training reference"
            self._draw_file_preview(self.ref_canvas, ref, label)
        else:
            self._draw_empty(self.ref_canvas, "Upload reference or enable matching training data")

    def _set_reference(self, path: str):
        self.reference_path.set(path)
        if path:
            self._draw_file_preview(self.ref_canvas, Path(path), "uploaded reference")
        self._refresh_training()

    def _draw_source(self):
        raw = self.source_path.get().strip()
        path = Path(raw) if raw else Path()
        if raw and path.exists():
            self._draw_file_preview(self.source_canvas, path, path.name)
        else:
            self._draw_empty(self.source_canvas, "Upload source video/image")
        self._refresh_recreate_source()

    def _draw_file_preview(self, canvas: tk.Canvas, path: Path, label: str):
        preview = path
        if path.suffix.lower() in VIDEO_EXTS:
            preview = self._extract_video_preview(path) or path
        if Image and ImageTk and preview.exists() and preview.suffix.lower() in (IMAGE_EXTS | {".jpg", ".jpeg"}):
            try:
                canvas.delete("all")
                w, h = max(canvas.winfo_width(), 360), max(canvas.winfo_height(), 200)
                img = Image.open(preview).convert("RGB")
                img.thumbnail((w - 28, h - 52))
                tk_img = ImageTk.PhotoImage(img)
                self.preview_images[str(canvas)] = tk_img
                canvas.create_rectangle(8, 8, w - 8, h - 8, outline=LINE, fill="#05090c")
                canvas.create_image(w // 2, h // 2 + 10, image=tk_img)
                canvas.create_text(16, 18, text=label, fill=ACCENT, anchor="nw", font=("Segoe UI", 10, "bold"))
                return
            except Exception:
                pass
        self._draw_empty(canvas, label)

    def _draw_empty(self, canvas: tk.Canvas, text: str):
        canvas.delete("all")
        w, h = max(canvas.winfo_width(), 360), max(canvas.winfo_height(), 200)
        canvas.create_rectangle(8, 8, w - 8, h - 8, outline=LINE, fill="#05090c")
        canvas.create_text(w // 2, h // 2, text=text, fill=MUTED, font=("Segoe UI", 12, "bold"), width=w - 40)

    def _extract_video_preview(self, path: Path) -> Path | None:
        out = UPLOADS_DIR / f"{path.stem}_preview.jpg"
        if out.exists() and out.stat().st_mtime >= path.stat().st_mtime:
            return out
        script = (
            "import cv2,sys; "
            "cap=cv2.VideoCapture(sys.argv[1]); ok,frame=cap.read(); "
            "sys.exit(1) if not ok else cv2.imwrite(sys.argv[2], frame)"
        )
        for py in (LTX_ROOT / ".runtime" / "venv" / "Scripts" / "python.exe", LTX_PYTHON):
            if not py.exists():
                continue
            try:
                result = subprocess.run(
                    [str(py), "-c", script, str(path), str(out)],
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                if result.returncode == 0 and out.exists():
                    return out
            except Exception:
                continue
        return out if out.exists() else None

    def _copy_upload(self, src: Path) -> Path:
        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        dest = UPLOADS_DIR / src.name
        if src.resolve() != dest.resolve():
            shutil.copy2(src, dest)
        return dest

    def _field(self, parent: tk.Frame, label: str, var: tk.StringVar):
        tk.Label(parent, text=label, bg=PANEL, fg=ACCENT, anchor="w", font=("Segoe UI", 9, "bold")).pack(fill="x", padx=18, pady=(8, 3))
        entry = tk.Entry(parent, textvariable=var, bg="#0b1014", fg=TEXT, insertbackground=TEXT, relief="flat")
        entry.pack(fill="x", padx=18)

    def _preview_box(self, parent: tk.Frame, label: str, height: int = 245) -> tk.Canvas:
        box = tk.Frame(parent, bg=BG)
        box.pack(side="left" if height <= 245 else "top", fill="both", expand=True, padx=8, pady=8)
        tk.Label(box, text=label, bg=BG, fg=ACCENT, anchor="w", font=("Segoe UI", 10, "bold")).pack(fill="x")
        canvas = tk.Canvas(box, height=height, bg=BG, highlightbackground=LINE, highlightthickness=1, bd=0)
        canvas.pack(fill="both", expand=True)
        self._draw_empty(canvas, label)
        return canvas

    def _button(self, parent, text: str, command, primary: bool = False, danger: bool = False) -> tk.Button:
        bg = "#68decf" if primary else ("#4b1822" if danger else "#1a242a")
        fg = "#08201c" if primary else TEXT
        return tk.Button(parent, text=text, command=command, bg=bg, fg=fg, activebackground=bg, relief="flat", padx=10, pady=8, font=("Segoe UI", 9, "bold"))

    def _title(self, parent: tk.Frame, text: str) -> tk.Label:
        return tk.Label(parent, text=text.upper(), bg=PANEL, fg=MUTED, font=("Segoe UI", 9, "bold"))

    def _write_training(self, text: str):
        if hasattr(self, "training_box"):
            self.training_box.delete("1.0", "end")
            self.training_box.insert("1.0", text)

    def _write_job(self, data):
        if not hasattr(self, "job_box"):
            return
        self.job_box.delete("1.0", "end")
        self.job_box.insert("1.0", json.dumps(data, indent=2) if not isinstance(data, str) else data)


def _align_up(value: int, multiple: int) -> int:
    return max(multiple, ((value + multiple - 1) // multiple) * multiple)


def _align_frames(frames: int) -> int:
    if frames < 9:
        return 9
    remainder = (frames - 1) % 8
    return frames if remainder == 0 else frames + (8 - remainder)


def _gemma_config(root: Path) -> dict:
    cfg = root / "config.json"
    if not cfg.exists():
        return {}
    try:
        data = json.loads(cfg.read_text(encoding="utf-8"))
        tc = data.get("text_config") or {}
        return {"num_hidden_layers": tc.get("num_hidden_layers"), "hidden_size": tc.get("hidden_size")}
    except Exception:
        return {}


def main():
    root = tk.Tk()
    Lemurian2Studio(root)
    root.mainloop()
