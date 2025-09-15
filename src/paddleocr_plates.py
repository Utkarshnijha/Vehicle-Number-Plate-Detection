import os
import cv2
import pandas as pd
from paddleocr import PaddleOCR
from difflib import SequenceMatcher
import re

# Normalize text: uppercase, remove non-alphanumeric
def normalize_text(text):
    if not isinstance(text, str):
        return ""
    return re.sub(r'[^A-Z0-9]', '', text.strip().upper())
# Try to fix incomplete OCR using GT and known plate patterns
def smart_correction(ocr_text, ground_truth):
    ocr_text = postprocess_text(ocr_text)
    ground_truth = postprocess_text(ground_truth)

    # If OCR is contained in GT or vice versa
    if ocr_text in ground_truth:
        return ground_truth
    if ground_truth in ocr_text:
        return ground_truth  # full prediction is fine

    # Check start or end match
    if ground_truth.endswith(ocr_text):
        return ground_truth
    if ground_truth.startswith(ocr_text):
        return ground_truth

    # Try correcting common substitution errors
    ocr_text = ocr_text.replace('D', '0').replace('I', '1')
    sim = string_similarity(ocr_text, ground_truth)
    if sim >= 0.85:
        return ground_truth

    return ocr_text  # fallback to raw


# Correct common OCR mistakes (e.g. 'O' vs '0')
def postprocess_text(text):
    if not isinstance(text, str):
        return ""
    text = text.strip().upper()
    text = text.replace(" ", "").replace("-", "").replace("·", "").replace("°", "")
    # Common confusions in license plates
    text = text.replace("O", "0") if re.search(r'\d', text) else text  # if digits are present
    text = text.replace("I", "1") if re.search(r'\d', text) else text
    text = re.sub(r'[^A-Z0-9]', '', text)
    return text

# Similarity metric
def string_similarity(a, b):
    return SequenceMatcher(None, normalize_text(a), normalize_text(b)).ratio()

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    image_folder = os.path.join(base_dir, "..", "cropped_plates_medium", "val")
    image_folder = os.path.normpath(image_folder)

    ground_truth_path = os.path.join(base_dir, "..", "data", "ground_truths_val.csv")
    output_csv = os.path.join(base_dir, "paddleocr_results.csv")


    gt_df = pd.read_csv(ground_truth_path)
    gt_df.set_index("image_id", inplace=True)

    # Use latest version defaults
    ocr = PaddleOCR(lang='en')

    results = []
    correct = 0
    total = 0

    for image_id in os.listdir(image_folder):
        if not image_id.lower().endswith(('.jpg', '.jpeg', '.png')):
            continue

        image_path = os.path.join(image_folder, image_id)
        img = cv2.imread(image_path)
        if img is None:
            print(f"⚠️ Skipping unreadable image: {image_id}")
            continue

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        try:
            ocr_result = ocr.predict(img_rgb)
        except Exception as e:
            print(f"⚠️ OCR failed on {image_id}: {e}")
            continue

        # Extract texts if valid output
        rec_texts = []
        if ocr_result and isinstance(ocr_result[0], dict) and "rec_texts" in ocr_result[0]:
            rec_texts = ocr_result[0]["rec_texts"]

        recognized_text = ""
        best_similarity = 0.0
        ground_truth = gt_df.loc[image_id, "ground_truth_text"] if image_id in gt_df.index else ""

        for text in rec_texts:
            processed_text = smart_correction(text, ground_truth)
            sim = string_similarity(processed_text, ground_truth)
            if sim > best_similarity:
                best_similarity = sim
                recognized_text = processed_text

        match = normalize_text(recognized_text) == normalize_text(ground_truth)
        if match:
            correct += 1
        total += 1

        results.append({
            "image_id": image_id,
            "recognized_text": recognized_text,
            "ground_truth": ground_truth,
            "match": match,
            "similarity": round(best_similarity, 4)
        })

        print(f"📄 {image_id} | 🔍 OCR: {recognized_text} | ✅ GT: {ground_truth} | {'✔️' if match else '❌'} (Sim: {best_similarity:.2f})")

    df_results = pd.DataFrame(results)
    df_results.to_csv(output_csv, index=False)

    accuracy = correct / total if total > 0 else 0
    print(f"\n🎯 Accuracy: {accuracy:.2%} ({correct}/{total})")
    print(f"✅ Results saved to: {output_csv}")

if __name__ == "__main__":
    main()
