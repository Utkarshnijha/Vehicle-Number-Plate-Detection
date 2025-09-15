import os
import shutil
import random

# CONFIG
IMG_DIR = '../data/images'
LABEL_DIR = '../data/labels'
TRAIN_IMG_DIR = '../data/images/train'
VAL_IMG_DIR = '../data/images/val'
TRAIN_LABEL_DIR = '../data/labels/train'
VAL_LABEL_DIR = '../data/labels/val'
SPLIT_RATIO = 0.8  # 80% train, 20% val

# Make output directories
os.makedirs(TRAIN_IMG_DIR, exist_ok=True)
os.makedirs(VAL_IMG_DIR, exist_ok=True)
os.makedirs(TRAIN_LABEL_DIR, exist_ok=True)
os.makedirs(VAL_LABEL_DIR, exist_ok=True)

# Get all image files
image_files = [f for f in os.listdir(IMG_DIR) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

# Shuffle
random.shuffle(image_files)

# Split
split_idx = int(len(image_files) * SPLIT_RATIO)
train_files = image_files[:split_idx]
val_files = image_files[split_idx:]

def move_files(file_list, img_target_dir, label_target_dir):
    for img_file in file_list:
        img_path = os.path.join(IMG_DIR, img_file)
        label_file = os.path.splitext(img_file)[0] + '.txt'
        label_path = os.path.join(LABEL_DIR, label_file)

        # Move image
        if os.path.exists(img_path):
            shutil.move(img_path, os.path.join(img_target_dir, img_file))

        # Move label
        if os.path.exists(label_path):
            shutil.move(label_path, os.path.join(label_target_dir, label_file))
        else:
            print(f"⚠️ Warning: Label not found for {img_file}")

# Move training files
move_files(train_files, TRAIN_IMG_DIR, TRAIN_LABEL_DIR)

# Move validation files
move_files(val_files, VAL_IMG_DIR, VAL_LABEL_DIR)

print(f"✅ Done. {len(train_files)} images in train, {len(val_files)} images in val.")
