# train_yolov5.py
import subprocess

# Change directory to yolov5
yolov5_dir = "yolov5"

# Training parameters
img_size = 640
batch_size = 16
epochs = 20
data_yaml = "../yolo_dataset/data.yaml"
weights = "yolov5s.pt"
name = "plate_yolov5"

# Build command
command = [
    "python", "train.py",
    "--img", str(img_size),
    "--batch", str(batch_size),
    "--epochs", str(epochs),
    "--data", data_yaml,
    "--weights", weights,
    "--name", name
]

print("🚀 Starting YOLOv5 training...")
print(" ".join(command))

# Run the command inside yolov5 folder
subprocess.run(command, cwd=yolov5_dir)

print("✅ Training complete.")
