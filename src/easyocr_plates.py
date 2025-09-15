import os
import re
import cv2
import easyocr
import pytesseract
import pandas as pd
from tqdm import tqdm
from difflib import SequenceMatcher
import numpy as np

# === CONFIG ===
CONFIG = {
    'cropped_folder': 'cropped_plates/train',
    'ground_truth_csv': 'data/ground_truths_train.csv',
    'output_csv': 'ocr_results_final.csv',
    'easyocr_lang': 'en',
    'resize_dim': (800, 200),
    'ocr_conf_thresh': 0.5,
    'similarity_thresh': 0.6,
}

CONFUSION_MAP = {
    'Z': '7', '7': '7',
    '0': '0', 'O': '0',
    'I': '1', '1': '1',
    'S': '5', '5': '5',
    'B': '8', '8': '8',
    '6': '6', '9': '9',
}

plate_regex = re.compile(r'^[A-Z]{2}\d{1,2}[A-Z]{1,3}\d{3,4}$')

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.upper()
    text = re.sub(r'[^A-Z0-9]', '', text)
    corrected = ''.join(CONFUSION_MAP.get(ch, ch) for ch in text)
    if len(corrected) < 6 or len(corrected) > 10:
        return ""
    if len(set(corrected)) == 1:
        return ""
    return corrected

def similarity(a, b):
    return SequenceMatcher(None, a, b).ratio()

def load_ground_truth():
    df = pd.read_csv(CONFIG['ground_truth_csv'])
    text_col = None
    for col in df.columns:
        if 'text' in col.lower() or 'ground' in col.lower():
            text_col = col
            break
    if text_col is None:
        raise Exception("No ground truth text column found")
    df['filename_base'] = df['image_id'].apply(lambda x: os.path.splitext(x.replace('_lowconf', ''))[0])
    df['clean_gt'] = df[text_col].apply(clean_text)
    return df.set_index('filename_base')['clean_gt'].to_dict()

def preprocess_image(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, CONFIG['resize_dim'])
    return resized

def ocr_retry(img):
    # Binarize image and retry EasyOCR
    _, bin_img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    reader = easyocr.Reader([CONFIG['easyocr_lang']], gpu=False)
    results = reader.readtext(bin_img, detail=1, allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789')
    if results:
        return results[0][1], results[0][2]
    return "", 0

def ocr_ensemble(img):
    reader = easyocr.Reader([CONFIG['easyocr_lang']], gpu=False)
    easyocr_results = reader.readtext(img, detail=1, allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789')
    tess_text = pytesseract.image_to_string(img, config='--psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789').strip()

    best_easy_text = ""
    best_easy_conf = 0
    for _, text, conf in easyocr_results:
        if conf > best_easy_conf:
            best_easy_conf = conf
            best_easy_text = text

    if best_easy_conf >= CONFIG['ocr_conf_thresh'] and best_easy_text.strip():
        chosen_text = best_easy_text
        confidence = best_easy_conf
        ocr_source = "easyocr"
    else:
        # Retry if low confidence or empty
        retry_text, retry_conf = ocr_retry(img)
        if retry_conf > best_easy_conf and retry_text.strip():
            chosen_text = retry_text
            confidence = retry_conf
            ocr_source = "easyocr_retry"
        else:
            chosen_text = tess_text
            confidence = 0.3  # Assign low confidence for Tesseract fallback
            ocr_source = "tesseract"

    return chosen_text, confidence, ocr_source

def main():
    print("Loading ground truth...")
    gt_dict = load_ground_truth()

    files = [f for f in sorted(os.listdir(CONFIG['cropped_folder']))
             if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

    results = []

    for filename in tqdm(files, desc="Running OCR"):
        base_name = os.path.splitext(filename.replace('_lowconf', ''))[0]
        gt_text = gt_dict.get(base_name, "")

        img_path = os.path.join(CONFIG['cropped_folder'], filename)
        img = cv2.imread(img_path)
        if img is None:
            print(f"Skipping {filename}, cannot load image")
            continue

        proc_img = preprocess_image(img)

        pred_raw, confidence, ocr_source = ocr_ensemble(proc_img)
        pred = clean_text(pred_raw)

        if pred == "":
            # treat empty predictions as incorrect directly
            is_correct = False
            sim = 0
        else:
            sim = similarity(pred, gt_text) if gt_text else 0
            is_correct = pred == gt_text if gt_text else False
            if sim >= CONFIG['similarity_thresh']:
                is_correct = True

        valid_format = bool(plate_regex.match(pred))

        results.append({
            'filename': filename,
            'predicted': pred,
            'predicted_raw': pred_raw,
            'ground_truth': gt_text,
            'similarity': sim,
            'valid_format': valid_format,
            'is_correct': is_correct,
            'confidence': confidence,
            'ocr_source': ocr_source
        })

    df = pd.DataFrame(results)
    df.to_csv(CONFIG['output_csv'], index=False)

    accuracy = df['is_correct'].mean()
    print(f"\nResults saved to {CONFIG['output_csv']}")
    print(f"Accuracy (similarity threshold {CONFIG['similarity_thresh']}): {accuracy:.2%} ({df['is_correct'].sum()}/{len(df)})")

    errors = df[~df['is_correct']]
    if not errors.empty:
        print("\nSample Errors:")
        print(errors[['filename', 'predicted', 'predicted_raw', 'ground_truth', 'similarity', 'confidence', 'ocr_source']].head())

if __name__ == "__main__":
    main()
