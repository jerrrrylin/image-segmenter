import sys
import threading
from pathlib import Path

import numpy as np
from PIL import Image
import tkinter as tk
from tkinterdnd2 import DND_FILES, TkinterDnD


SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MIN_AREA_RATIO = 0.01  # masks below 1% of image area are noise


def get_device() -> str:
    """Return 'cuda' if available, else 'cpu'."""
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def validate_image(path: str) -> bool:
    """Check if the file has a supported image extension."""
    return Path(path).suffix.lower() in SUPPORTED_EXTENSIONS


def generate_output_paths(image_path: Path, count: int) -> list[Path]:
    """Generate output file paths: originalname_1.png, originalname_2.png, ..."""
    stem = image_path.stem
    parent = image_path.parent
    return [parent / f"{stem}_{i + 1}.png" for i in range(count)]


def filter_masks(masks: list[dict], image_shape: tuple[int, int]) -> list[dict]:
    """Remove masks with area < 1% of total image area, sort by area descending."""
    h, w = image_shape[:2]
    total_area = h * w
    min_area = total_area * MIN_AREA_RATIO
    filtered = [m for m in masks if m["area"] >= min_area]
    filtered.sort(key=lambda m: m["area"], reverse=True)
    return filtered


def mask_to_transparent_png(image_np: np.ndarray, mask: dict) -> Image.Image:
    """Extract the masked region as a cropped RGBA image with transparent background."""
    segmentation = mask["segmentation"]  # HW bool array
    bbox = mask["bbox"]  # [x, y, w, h]
    x, y, w, h = bbox

    rgba = np.zeros((*image_np.shape[:2], 4), dtype=np.uint8)
    rgba[:, :, :3] = image_np
    rgba[:, :, 3] = (segmentation * 255).astype(np.uint8)

    cropped = rgba[y : y + h, x : x + w]
    return Image.fromarray(cropped, "RGBA")


class SAM2Segmenter:
    """Lazy-loads SAM2 model and runs automatic mask generation."""

    def __init__(self):
        self._mask_generator = None

    def _load_model(self):
        from sam2 import SAM2AutomaticMaskGenerator

        device = get_device()
        self._mask_generator = SAM2AutomaticMaskGenerator.from_pretrained(
            "facebook/sam2.1-hiera-large",
            device=device,
        )

    def segment(self, image_path: str) -> list[Image.Image]:
        """Run SAM2 on an image, return list of cropped transparent RGBA images."""
        if self._mask_generator is None:
            self._load_model()

        image = Image.open(image_path).convert("RGB")
        image_np = np.array(image)

        masks = self._mask_generator.generate(image_np)
        masks = filter_masks(masks, image_np.shape)

        return [mask_to_transparent_png(image_np, m) for m in masks]

    def process_and_save(
        self, image_path: str, status_callback=None
    ) -> list[Path]:
        """Segment an image and save each object as a transparent PNG.

        Returns list of saved file paths.
        """
        images = self.segment(image_path)
        if not images:
            return []

        paths = generate_output_paths(Path(image_path), len(images))
        for img, path in zip(images, paths):
            img.save(str(path))

        return paths


class SegmenterApp:
    """tkinterdnd2 GUI with drag-and-drop support."""

    def __init__(self):
        self.root = TkinterDnD.Tk()
        self.root.title("图片智能抠图工具")
        self.root.geometry("500x400")
        self.root.resizable(False, False)

        self._center_window()
        self._build_ui()

        self._processing = False
        self._segmenter = SAM2Segmenter()

    def _center_window(self):
        self.root.update_idletasks()
        w = self.root.winfo_width()
        h = self.root.winfo_height()
        x = (self.root.winfo_screenwidth() // 2) - (w // 2)
        y = (self.root.winfo_screenheight() // 2) - (h // 2)
        self.root.geometry(f"+{x}+{y}")

    def _build_ui(self):
        self.drop_frame = tk.Frame(
            self.root, bg="#f0f0f0", bd=2, relief="groove"
        )
        self.drop_frame.pack(fill="both", expand=True, padx=20, pady=20)

        self.drop_label = tk.Label(
            self.drop_frame,
            text="将图片拖拽到此处",
            font=("Microsoft YaHei", 16),
            fg="#999999",
            bg="#f0f0f0",
        )
        self.drop_label.pack(expand=True)

        self.status_var = tk.StringVar(value="等待拖入图片...")
        self.status_bar = tk.Label(
            self.root,
            textvariable=self.status_var,
            bd=1,
            relief="sunken",
            anchor="w",
            font=("Microsoft YaHei", 9),
        )
        self.status_bar.pack(fill="x", side="bottom")

        self.drop_frame.drop_target_register(DND_FILES)
        self.drop_frame.dnd_bind("<<Drop>>", self._on_drop)

    def _on_drop(self, event):
        if self._processing:
            return

        raw = event.data
        if sys.platform == "win32":
            files = []
            for part in self._parse_drop(raw):
                p = part.strip("{}")
                if validate_image(p):
                    files.append(p)
        else:
            files = [
                p.strip()
                for p in raw.split()
                if validate_image(p.strip())
            ]

        if not files:
            self.status_var.set("不支持的格式")
            return

        self._processing = True
        self.drop_label.config(text="处理中，请稍候...")
        thread = threading.Thread(
            target=self._process_queue, args=(files,), daemon=True
        )
        thread.start()

    def _parse_drop(self, raw: str) -> list[str]:
        """Parse Windows drop data, handling space-in-path with curly braces."""
        parts = []
        current = ""
        in_braces = False
        for ch in raw:
            if ch == "{":
                in_braces = True
            elif ch == "}":
                in_braces = False
            elif ch == " " and not in_braces:
                if current:
                    parts.append(current)
                    current = ""
                continue
            current += ch
        if current:
            parts.append(current)
        return parts

    def _process_queue(self, files: list[str]):
        total = len(files)
        for idx, fpath in enumerate(files, 1):
            name = Path(fpath).name
            self.root.after(
                0, self.status_var.set, f"正在处理：{name} ({idx}/{total})..."
            )
            try:
                saved = self._segmenter.process_and_save(fpath)
                if not saved:
                    self.root.after(
                        0,
                        self.status_var.set,
                        f"{name}：未检测到物体",
                    )
                else:
                    out_dir = str(Path(fpath).parent)
                    msg = f"完成！已保存 {len(saved)} 张图片到 {out_dir}"
                    self.root.after(0, self.status_var.set, msg)
            except Exception as e:
                self.root.after(
                    0, self._show_error, f"处理 {name} 时出错：{e}"
                )
                break

        self._processing = False
        self.root.after(
            0,
            self.drop_label.config,
            {"text": "将图片拖拽到此处"},
        )
        if total == 1:
            pass  # status already set above
        else:
            self.root.after(
                0,
                self.status_var.set,
                f"全部完成！共处理 {total} 张图片",
            )

    def _show_error(self, msg: str):
        import tkinter.messagebox
        tkinter.messagebox.showerror("错误", msg)
        self.status_var.set("等待拖入图片...")
        self.drop_label.config(text="将图片拖拽到此处")
        self._processing = False

    def run(self):
        self.root.mainloop()


if __name__ == "__main__":
    import tkinter.messagebox

    app = SegmenterApp()
    app.run()
