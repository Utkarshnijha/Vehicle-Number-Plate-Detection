import os
import torch
from ultralytics import YOLO


def get_project_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    # Patch PyTorch's load for compatibility
    original_load = torch.load

    def patched_load(*args, **kwargs):
        kwargs['weights_only'] = False
        return original_load(*args, **kwargs)

    torch.load = patched_load

    # Paths
    project_root = get_project_root()
    yaml_path = os.path.join(project_root, "yolo_dataset", "data.yaml")

    # Load YOLOv8 model (choose between 'n', 's', 'm', etc.)
    model = YOLO("yolov8m.pt")  # or "yolov8s.pt", "yolov8m.pt", etc.

    # Train configuration
    model.train(
        data=yaml_path,
        epochs=5,
        imgsz=640,
        batch=4,
        patience=10,
        workers=4,
        project=os.path.join(project_root, "runs"),
        name="plate_detect_yolov8m",  # change this per model
        augment=True,
        verbose=True
    )

    # Restore original load behavior
    torch.load = original_load


if __name__ == "__main__":
    main()
