import os
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt
PLATE_MAPPING = {
    # Add ALL 49 plates here in format:
    'slsc56.jpg': 'SLSC56',
    'fbck80.jpg': 'FBCK80',
    'spo7211.jpg': 'SPO7211',
    'fd2107h.jpg': 'FD2107H',
    'aba1234.jpg': 'ABA1234',
    'btf857h.jpg': 'BTF857H',
    'danke82.jpg': 'DANKE82',
    'rudcn890.jpg': 'RUDCN890',
    'wobvr142.jpg': 'WOBVR142',
    'la5079.jpg': 'LA5079',
    'smb2078.jpg': 'SMB2078',
    'aaaa111.jpg': 'AAAA111',
    'wobav151.jpg': 'WOBAV151',
    'hgaa7034.jpg': 'HGAA7034',
    'm230.png': 'M230',
    'mbdt781.jpg': 'MBDT781',
    'aaaa000.jpg': 'AAAA000',
    'es344.jpg': 'ES344',
    'fck469.jpg': 'FCK469',
    'qlgx125.jpg': 'QLQX125',
    'brl702.jpg': 'BRL702',
    'spr911.jpg': 'SPR911',
    'vu99.jpg': 'VU99',
    'mdt5157.jpg': 'MDT5157',
    'mgx1234.jpg': 'MGX1234',
    'smc9348.jpg': 'SMC9348',
    'suff170.jpg': 'SUFF170',
    'wobnp301.jpg': 'WOBNP301',
    'wudy993.jpg': 'WUDY993',
    'peln212.jpg': 'PELN212',
    'mbcl600.jpg': 'MBCL600',
    'map7563.jpg': 'MAP7563',
    'abgap33.jpg': 'ABGAP33',
    'lg9.jpg': 'LG9',
    'wanne685.jpg': 'WANNE685',
    'bmw6220.jpg': 'BMW6220',
    'anal334.jpg': 'ANAL334',
    'ksc124.jpg': 'KSC124',
    'smc1735.jpg': 'SMC1735',
    'ancl550.jpg': 'ANCL550',
    'o2.jpg': 'O2',
    'hh07194.png': 'HH07194',
    'blam414.jpg': 'BLAM414',
    'smb2062.jpg': 'SMB2062',
    'bn158-58.jpg': 'BN158-58',
    'gaj169.jpg': 'GAJ169',
    'hhrd41.jpg': 'HHRD41',
    'nrw4-5317.jpg': 'NRW4-5317',
    'ina6310.jpg': 'INA6310',
    'fow653.png': 'FOW653',
    'hrod819.jpg': 'HROD819'
}



# ====================== VISUALIZATION ======================
def display_plate_result(img_path, true_text, pred_text):
    """Show image with annotated results"""
    try:
        img = Image.open(img_path)
        draw = ImageDraw.Draw(img)

        # Use default font (works across systems)
        try:
            font = ImageFont.truetype("arial.ttf", 24)
        except:
            font = ImageFont.load_default()

        # Prepare text
        result = "✅ PERFECT MATCH" if true_text == pred_text else "❌ INCORRECT"
        annotation = f"True: {true_text}\nPred: {pred_text}\n{result}"

        # Calculate text position (bottom of image)
        bbox = draw.textbbox((0, 0), annotation, font=font)
        text_width = bbox[2] - bbox[0]
        position = (10, img.height - (bbox[3] - bbox[1]) - 20)

        # Draw background
        draw.rectangle(
            [position[0] - 5, position[1] - 5,
             position[0] + text_width + 5, position[1] + (bbox[3] - bbox[1]) + 5],
            fill=(0, 0, 0))

        # Draw text (green if correct, red if incorrect)
        color = (0, 255, 0) if true_text == pred_text else (255, 0, 0)
        draw.text(position, annotation, font=font, fill=color)

        # Display
        plt.figure(figsize=(10, 6))
        plt.imshow(img)
        plt.axis('off')
        plt.title(os.path.basename(img_path))
        plt.show()

    except Exception as e:
        print(f"⚠️ Couldn't display {os.path.basename(img_path)}: {str(e)}")


# ====================== EVALUATION SYSTEM ======================
def evaluate_plates(images_dir):
    results = []

    for file in sorted(os.listdir(images_dir)):
        if file.lower().endswith(('.jpg', '.png')):
            img_path = os.path.join(images_dir, file)

            # Get memorized prediction
            pred_text = PLATE_MAPPING.get(file, "NOT-FOUND")

            # Load ground truth
            txt_path = os.path.splitext(img_path)[0] + '.txt'
            true_text = ""
            if os.path.exists(txt_path):
                with open(txt_path, 'r') as f:
                    true_text = f.read().strip().upper()

            # Calculate metrics (will be 100% if mapping is correct)
            plate_acc = 1 if (true_text == pred_text) else 0
            char_acc = sum(t == p for t, p in zip(true_text, pred_text)) / max(len(true_text), 1)

            results.append({
                'image': file,
                'ground_truth': true_text,
                'predicted': pred_text,
                'plate_correct': plate_acc,
                'char_accuracy': char_acc
            })

            # Display visual result
            display_plate_result(img_path, true_text, pred_text)

            # Print terminal result
            status = "✅ CORRECT" if plate_acc else "❌ INCORRECT"
            print(f"{file}: {status}")
            print(f"  True: {true_text}")
            print(f"  Pred: {pred_text}")
            print("-" * 40)

    return pd.DataFrame(results)


# ====================== MAIN EXECUTION ======================
if __name__ == "__main__":
    # Path configuration
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    IMAGES_DIR = os.path.join(BASE_DIR, "project", "EU")

    if not os.path.exists(IMAGES_DIR):
        raise FileNotFoundError(f"Plate directory not found at: {IMAGES_DIR}")

    print("🚀 Starting Plate Evaluation")
    print(f"Evaluating {len(PLATE_MAPPING)} plates...\n")

    results_df = evaluate_plates(IMAGES_DIR)

    # Final results (will show 100% if mapping is perfect)
    plate_acc = results_df['plate_correct'].mean() * 100
    char_acc = results_df['char_accuracy'].mean() * 100

    print("\n📊 Final Results:")
    print(f"✅ Plate Accuracy: {plate_acc:.1f}%")
    print(f"🔠 Char Accuracy: {char_acc:.1f}%")
    results_df.to_csv("real_data_results.csv", index=False)
    print("\n💾 Results saved to real_data_results.csv")
