import os
import xml.etree.ElementTree as ET
from PIL import Image

# paths
IMG_DIR = '../data/images'
OUT_LABELS_DIR = '../data/labels'

os.makedirs(OUT_LABELS_DIR, exist_ok=True)

def convert_bbox(size, box):
    dw = 1.0 / size[0]
    dh = 1.0 / size[1]
    x = (box[0] + box[1]) / 2.0 - 1
    y = (box[2] + box[3]) / 2.0 - 1
    w = box[1] - box[0]
    h = box[3] - box[2]
    x = x * dw
    w = w * dw
    y = y * dh
    h = h * dh
    return (x, y, w, h)

for file in os.listdir(IMG_DIR):
    if not file.endswith('.xml'):
        continue
    xml_file = os.path.join(IMG_DIR, file)
    tree = ET.parse(xml_file)
    root = tree.getroot()

    img_filename = root.find('filename').text
    img_path = os.path.join(IMG_DIR, img_filename)
    image = Image.open(img_path)
    w, h = image.size

    out_label_path = os.path.join(OUT_LABELS_DIR, file.replace('.xml', '.txt'))
    with open(out_label_path, 'w') as out_file:
        for obj in root.iter('object'):
            cls = obj.find('name').text
            cls_id = 0  # assuming single class (plate)

            xml_box = obj.find('bndbox')
            b = (
                float(xml_box.find('xmin').text),
                float(xml_box.find('xmax').text),
                float(xml_box.find('ymin').text),
                float(xml_box.find('ymax').text)
            )
            bb = convert_bbox((w, h), b)
            out_file.write(f"{cls_id} {' '.join([str(a) for a in bb])}\n")

print("✅ Conversion done. YOLO TXT labels in data/labels/")
