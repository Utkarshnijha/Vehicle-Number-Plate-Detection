import os
from PIL import Image, ImageEnhance
import numpy as np
import torch
from ultralytics import YOLO


def get_project_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_yolo_model_safe(model_path):
    original_load = torch.load

    def patched_load(*args, **kwargs):
        kwargs['weights_only'] = False
        return original_load(*args, **kwargs)

    torch.load = patched_load
    model = YOLO(model_path)
    torch.load = original_load
    return model


def detect_and_crop_plates_batch(
        images_folder,
        output_folder="cropped_plates",
        padding=15,
        min_w=50,
        min_h=20,
        conf_thresh=0.45,
        iou_thresh=0.4,
        top_k=None,  # None = keep all valid
        enhance_contrast=True,
        model_path="models/yolov8_nano.pt",
        log_summary=False
):
    project_root = get_project_root()
    model_full_path = os.path.join(project_root, model_path)
    output_dir = os.path.join(project_root, output_folder)
    os.makedirs(output_dir, exist_ok=True)

    model = load_yolo_model_safe(model_full_path)

    image_files = sorted([
        f for f in os.listdir(images_folder)
        if f.lower().endswith(('.jpg', '.jpeg', '.png'))
    ])

    stats = {"total": 0, "saved": 0, "skipped": 0, "toosmall": 0, "lowconf": 0}

    for img_file in image_files:
        img_path = os.path.join(images_folder, img_file)

        # Load image and enhance if needed
        img = Image.open(img_path).convert("RGB")
        if enhance_contrast:
            enhancer = ImageEnhance.Contrast(img)
            img = enhancer.enhance(1.5)
        img_np = np.array(img)

        # Detect with normal threshold
        results = model(img_np, conf=conf_thresh, iou=iou_thresh)[0]
        boxes = results.boxes

        # Fallback: detect with lower confidence if none found
        if boxes is None or len(boxes) == 0:
            results = model(img_np, conf=0.25)[0]
            boxes = results.boxes
            if boxes is not None and len(boxes) > 0:
                stats["lowconf"] += 1

        orig_img = results.orig_img
        h, w = orig_img.shape[:2]
        base_name = os.path.splitext(img_file)[0]

        if boxes is None or len(boxes) == 0:
            stats["skipped"] += 1
            stats["total"] += 1
            continue

        # Filter by confidence and plate-like shape (wide)
        mask = (boxes.conf >= max(conf_thresh - 0.1, 0.25)) & ((boxes.xywh[:, 2] / boxes.xywh[:, 3]) > 1.8)
        boxes = boxes[mask]

        if len(boxes) == 0:
            stats["skipped"] += 1
            stats["total"] += 1
            continue

        # Sort by area (largest boxes first)
        areas = boxes.xywh[:, 2] * boxes.xywh[:, 3]
        sorted_idx = torch.argsort(areas, descending=True)
        boxes = boxes[sorted_idx]

        # Limit number of boxes (optional)
        if top_k is not None:
            boxes = boxes[:top_k]

        for i, box in enumerate(boxes.xyxy):
            x1, y1, x2, y2 = map(int, box.tolist())

            # Padding (percent-based)
            pad_w = min(padding, int(0.1 * (x2 - x1)))
            pad_h = min(padding, int(0.1 * (y2 - y1)))
            x1 = max(0, x1 - pad_w)
            y1 = max(0, y1 - pad_h)
            x2 = min(w, x2 + pad_w)
            y2 = min(h, y2 + pad_h)

            cropped = orig_img[y1:y2, x1:x2]
            ch, cw = cropped.shape[:2]

            if cw < min_w or ch < min_h:
                stats["toosmall"] += 1
                continue

            conf = boxes.conf[i].item()
            conf_tag = "_lowconf" if conf < conf_thresh else ""
            if len(boxes) == 1:
                plate_name = f"{base_name}{conf_tag}.jpeg"
            else:
                plate_name = f"{base_name}_{i + 1}{conf_tag}.jpeg"
            save_path = os.path.join(output_dir, plate_name)
            Image.fromarray(cropped).save(save_path)
            stats["saved"] += 1
            print(f"✅ Saved: {save_path} ({cw}x{ch}, conf: {conf:.2f})")

        stats["total"] += 1

    # Summary
    print(f"\n🔍 Detection Summary for: {os.path.basename(images_folder)}")
    print(f"🔹 Total images processed: {len(image_files)}")
    print(f"✅ Plates saved: {stats['saved']}")
    print(f"🟡 Low confidence plates: {stats['lowconf']}")
    print(f"❌ Skipped (no detection): {stats['skipped']}")
    print(f"⚠️ Skipped (too small): {stats['toosmall']}")

    if stats["saved"] == 0:
        print("⚠️ No plates were saved. Check thresholds or model performance.")

    if log_summary:
        log_path = os.path.join(output_dir, "summary.txt")
        with open(log_path, "w") as f:
            for k, v in stats.items():
                f.write(f"{k}: {v}\n")


if __name__ == "__main__":
    project_root = get_project_root()
    folders = ["train", "val"]
    for split in folders:
        images_folder = os.path.join(project_root, "yolo_dataset", "images", split)

        output_folder = os.path.join("cropped_plates_medium", split)

        if not os.path.exists(images_folder):
            print(f"❌ Image folder not found: {images_folder}")
            continue

        print(f"\n📁 Processing folder: {images_folder}")
        detect_and_crop_plates_batch(
            images_folder=images_folder,
            output_folder=output_folder,
            conf_thresh=0.45,
            iou_thresh=0.4,
            top_k=None,  # Keep all plates that pass filters
            enhance_contrast=True,

            model_path="models/yolov8_medium.pt",# Change to best_s.pt to compare later
            log_summary=True
        )
