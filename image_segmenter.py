import sys
import threading
from pathlib import Path

import numpy as np
from PIL import Image

# GUI-related imports - only import when actually needed
tk = None
DND_FILES = None
TkinterDnD = None

def _init_gui():
    """Lazy-import GUI dependencies to avoid import errors for non-GUI usage."""
    global tk, DND_FILES, TkinterDnD
    if tk is None:
        import tkinter as tk
        from tkinterdnd2 import DND_FILES, TkinterDnD
    return tk, DND_FILES, TkinterDnD


SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MIN_AREA_RATIO = 0.003  # masks below 0.3% of image area are noise
MAX_BG_RATIO = 0.45  # masks above 45% of image area are background
MAX_SIDE = 2048  # max dimension for SAM2 input to avoid CUDA OOM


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
    """Remove background/small masks, merge overlapping masks, sort by area descending."""
    h, w = image_shape[:2]
    total_area = h * w
    min_area = total_area * MIN_AREA_RATIO
    max_bg_area = total_area * MAX_BG_RATIO
    filtered = [
        m for m in masks
        if min_area <= m["area"] <= max_bg_area
    ]
    filtered.sort(key=lambda m: m["area"], reverse=True)
    return _merge_overlapping_masks(filtered)


def _merge_overlapping_masks(
    masks: list[dict],
    pixel_threshold: float = 0.5,
    bbox_iou_threshold: float = 0.1,
) -> list[dict]:
    """Merge masks based on pixel overlap, then bbox proximity.

    Pass 1: merge if >pixel_threshold of j's pixels overlap with i.
    Pass 2: merge if bbox IoU > bbox_iou_threshold (catches adjacent parts).
    """
    if not masks:
        return masks

    merged = [dict(m) for m in masks]
    keep = [True] * len(merged)

    # Pass 1: pixel overlap
    for i in range(len(merged)):
        if not keep[i]:
            continue
        seg_i = merged[i]["segmentation"]
        for j in range(i + 1, len(merged)):
            if not keep[j]:
                continue
            seg_j = merged[j]["segmentation"]
            overlap = np.logical_and(seg_i, seg_j).sum()
            if seg_j.sum() > 0 and overlap / seg_j.sum() > pixel_threshold:
                merged[i]["segmentation"] = np.logical_or(seg_i, seg_j)
                merged[i]["area"] = int(merged[i]["segmentation"].sum())
                merged[i]["bbox"] = _union_bbox(merged[i]["bbox"], merged[j]["bbox"])
                seg_i = merged[i]["segmentation"]
                keep[j] = False

    # Pass 2: bbox IoU (merges adjacent parts of the same object)
    for i in range(len(merged)):
        if not keep[i]:
            continue
        for j in range(i + 1, len(merged)):
            if not keep[j]:
                continue
            iou = _bbox_iou(merged[i]["bbox"], merged[j]["bbox"])
            if iou > bbox_iou_threshold:
                merged[i]["segmentation"] = np.logical_or(
                    merged[i]["segmentation"], merged[j]["segmentation"]
                )
                merged[i]["area"] = int(merged[i]["segmentation"].sum())
                merged[i]["bbox"] = _union_bbox(merged[i]["bbox"], merged[j]["bbox"])
                keep[j] = False

    result = [merged[i] for i in range(len(merged)) if keep[i]]
    result.sort(key=lambda m: m["area"], reverse=True)
    return result


def _bbox_iou(a: list, b: list) -> float:
    """IoU of two [x, y, w, h] bounding boxes."""
    ax, ay, aw, ah = [int(v) for v in a]
    bx, by, bw, bh = [int(v) for v in b]
    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)
    if x1 >= x2 or y1 >= y2:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def _union_bbox(a: list, b: list) -> list:
    """Compute the union bounding box of two [x, y, w, h] boxes."""
    ax, ay, aw, ah = [int(v) for v in a]
    bx, by, bw, bh = [int(v) for v in b]
    x1 = min(ax, bx)
    y1 = min(ay, by)
    x2 = max(ax + aw, bx + bw)
    y2 = max(ay + ah, by + bh)
    return [x1, y1, x2 - x1, y2 - y1]


def mask_to_transparent_png(image_np: np.ndarray, mask: dict) -> Image.Image:
    """Extract the masked region as a cropped RGBA image with transparent background."""
    segmentation = mask["segmentation"]  # HW bool array
    bbox = mask["bbox"]  # [x, y, w, h]
    x, y, w, h = (int(v) for v in bbox)

    rgba = np.zeros((*image_np.shape[:2], 4), dtype=np.uint8)
    rgba[:, :, :3] = image_np
    rgba[:, :, 3] = (segmentation * 255).astype(np.uint8)

    cropped = rgba[y : y + h, x : x + w]
    return Image.fromarray(cropped, "RGBA")


def _rescale_mask(mask: dict, scale: float, orig_w: int, orig_h: int) -> dict:
    """Rescale a SAM2 mask from a resized image back to original dimensions."""
    from PIL import Image as PILImage

    seg = mask["segmentation"]
    h, w = seg.shape

    seg_img = PILImage.fromarray(seg.astype(np.uint8) * 255)
    seg_resized = seg_img.resize((orig_w, orig_h), PILImage.NEAREST)
    new_seg = np.array(seg_resized) > 127

    bbox = mask["bbox"]
    x, y, bw, bh = (int(v * scale) for v in bbox)
    x = max(0, min(x, orig_w - 1))
    y = max(0, min(y, orig_h - 1))
    bw = max(1, min(bw, orig_w - x))
    bh = max(1, min(bh, orig_h - y))

    return {
        "segmentation": new_seg,
        "bbox": [x, y, bw, bh],
        "area": int(new_seg.sum()),
    }


class SAM2Segmenter:
    """Lazy-loads SAM2 model and runs automatic mask generation."""

    def __init__(self):
        self._mask_generator = None

    def _load_model(self):
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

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
        orig_w, orig_h = image.size

        # Scale down large images to avoid CUDA OOM
        scale = 1.0
        if max(orig_w, orig_h) > MAX_SIDE:
            scale = MAX_SIDE / max(orig_w, orig_h)
            new_w, new_h = int(orig_w * scale), int(orig_h * scale)
            small = image.resize((new_w, new_h), Image.LANCZOS)
            image_np = np.array(small)
        else:
            image_np = np.array(image)

        masks = self._mask_generator.generate(image_np)
        masks = filter_masks(masks, image_np.shape)

        if scale != 1.0:
            # Scale masks back to original image size and extract from original
            return [
                mask_to_transparent_png(
                    np.array(image),
                    _rescale_mask(m, 1.0 / scale, orig_w, orig_h),
                )
                for m in masks
            ]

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
        _init_gui()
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
        _init_gui()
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
        _init_gui()
        import tkinter.messagebox
        tkinter.messagebox.showerror("错误", msg)
        self.status_var.set("等待拖入图片...")
        self.drop_label.config(text="将图片拖拽到此处")
        self._processing = False

    def run(self):
        self.root.mainloop()


if __name__ == "__main__":
    _init_gui()
    import tkinter.messagebox

    app = SegmenterApp()
    app.run()
