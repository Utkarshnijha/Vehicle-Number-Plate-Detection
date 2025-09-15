import os

def count_files(path, exts):
    return len([f for f in os.listdir(path) if f.lower().endswith(exts)])

train_images = count_files('data/images/train', ('.jpg', '.jpeg', '.png'))
val_images = count_files('data/images/val', ('.jpg', '.jpeg', '.png'))
train_labels = count_files('data/labels/train', ('.txt',))
val_labels = count_files('data/labels/val', ('.txt',))

print(f"Train images: {train_images}")
print(f"Val images: {val_images}")
print(f"Train labels: {train_labels}")
print(f"Val labels: {val_labels}")
