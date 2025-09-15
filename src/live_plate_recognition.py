import cv2
import torch
import numpy as np
import easyocr
from ultralytics import YOLO

# Load YOLOv8 trained model
model = YOLO("../models/yolov8_nano.pt")  # or yolov8_s.pt
if torch.cuda.is_available():
    model.to("cuda")
# Load OCR engine
reader = easyocr.Reader(['en'])

# Webcam setup
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Webcam not found.")
    exit()

print("🎥 Press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    plate_text = "🔍 Detecting..."

    # Run detection
    results = model(frame, conf=0.4)[0]
    boxes = results.boxes

    if boxes is not None and len(boxes) > 0:
        for box in boxes.xyxy:
            x1, y1, x2, y2 = map(int, box.tolist())

            # Crop and validate size
            plate_crop = frame[y1:y2, x1:x2]
            if plate_crop.shape[0] < 20 or plate_crop.shape[1] < 60:
                continue

            # OCR
            ocr_result = reader.readtext(plate_crop)
            if ocr_result:
                plate_text = ocr_result[0][1]  # Best guess

                # Draw plate box + text
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, plate_text, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
                break  # Only show one plate

    # Display main message
    cv2.putText(frame, f"Plate: {plate_text}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    # Show frame
    cv2.imshow("🔴 Live License Plate Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
