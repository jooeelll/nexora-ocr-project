import os
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
from PIL import Image
import fitz
import json
import csv

# --- CONFIGURATION ---
# Change this to "invoice.pdf" or any other filename as needed
TARGET_FILE = "Quotation-4083.pdf" 
# ---------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models", "layoutlmv3")

funsd_labels = {
    "0": "Other", "1": "HEADER", "2": "HEADER",
    "3": "QUESTION", "4": "QUESTION",
    "5": "ANSWER", "6": "ANSWER"
}

# Initialize the Tokenizer and AI Session
tokenizer = Tokenizer.from_file(os.path.join(MODEL_DIR, "tokenizer.json"))
session = ort.InferenceSession(os.path.join(MODEL_DIR, "model.onnx"), providers=['CPUExecutionProvider'])

def process_layout(pdf_path, ocr_results):
    """LayoutLMv3 Inference with strict Token-Word alignment."""
    # 1. Image Processing
    doc = fitz.open(pdf_path)
    page = doc.load_page(0)
    pix = page.get_pixmap()
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples).resize((224, 224))
    
    # Normalize image for model patches
    pixel_values = (np.array(img).astype(np.float32).transpose(2, 0, 1) / 255.0 - 0.5) / 0.5
    pixel_values = np.expand_dims(pixel_values, axis=0)

    # 2. Token-Word Alignment
    words = [row['Text'] for row in ocr_results]
    encoding = tokenizer.encode(words, is_pretokenized=True)
    token_ids, word_map = encoding.ids, encoding.word_ids

    final_input_ids, final_bbox = [], []

    for i, t_id in enumerate(token_ids):
        if len(final_input_ids) >= 512: break
        
        word_idx = word_map[i]
        if word_idx is not None:
            # Word was split; repeat box for every token
            row = ocr_results[word_idx]
            final_input_ids.append(t_id)
            # Scale coordinates to 1000-grid
            final_bbox.append([
                int(float(row['Xmin']) * 1000), int(float(row['Ymin']) * 1000),
                int(float(row['Xmax']) * 1000), int(float(row['Ymax']) * 1000)
            ])
        else:
            final_input_ids.append(t_id)
            final_bbox.append([0, 0, 0, 0])

    # 3. Strict 512 Padding
    actual_len = len(final_input_ids)
    input_ids = np.zeros((1, 512), dtype=np.int64)
    bbox_input = np.zeros((1, 512, 4), dtype=np.int64)
    attention_mask = np.zeros((1, 512), dtype=np.int64)

    input_ids[0, :actual_len] = final_input_ids
    bbox_input[0, :actual_len] = final_bbox
    attention_mask[0, :actual_len] = 1

    # 4. Inference
    outputs = session.run(None, {
        "input_ids": input_ids,
        "bbox": bbox_input,
        "attention_mask": attention_mask,
        "pixel_values": pixel_values
    })
    
    return np.argmax(outputs[0], axis=-1)[0], word_map

def group_and_link(ocr_data, predictions, word_map):
    """Groups words into entities and links Keys to Values."""
    entities, current_ent, seen_words = [], None, set()
    # Process the first page content
    page1_data = ocr_data[:150] 

    for i, word_idx in enumerate(word_map):
        if word_idx is None or word_idx in seen_words or word_idx >= len(page1_data) or i >= 512:
            continue
        
        label = funsd_labels.get(str(predictions[i]), "Other")
        row = page1_data[word_idx]
        x_min, y_min = float(row['Xmin']), float(row['Ymin'])
        
        if label != "Other":
            # Grouping logic: check for label change or large physical gap
            is_new = not current_ent or label != current_ent['label'] or \
                     abs(y_min - current_ent['box'][1]) > 0.02 or \
                     (x_min - current_ent['box'][2]) > 0.04

            if is_new:
                if current_ent: entities.append(current_ent)
                current_ent = {"text": row['Text'], "label": label, 
                               "box": [x_min, y_min, float(row['Xmax']), float(row['Ymax'])]}
            else:
                current_ent["text"] += " " + row['Text']
                current_ent["box"][2] = max(current_ent["box"][2], float(row['Xmax']))
                current_ent["box"][3] = max(current_ent["box"][3], float(row['Ymax']))
        seen_words.add(word_idx)

    if current_ent: entities.append(current_ent)
    
    # Precise Row-Based Linking
    results = {}
    qs = [e for e in entities if e['label'] == 'QUESTION']
    ans = [e for e in entities if e['label'] == 'ANSWER']

    for q in qs:
        q_y_center = (q['box'][1] + q['box'][3]) / 2
        line_matches = []
        for a in ans:
            # Check for horizontal alignment (same line)
            if a['box'][1] <= q_y_center <= a['box'][3] or q['box'][1] <= (a['box'][1]+a['box'][3])/2 <= q['box'][3]:
                if a['box'][0] >= q['box'][0]: # Answer must be to the right
                    line_matches.append((a['box'][0] - q['box'][2], a['text']))
        
        if line_matches:
            line_matches.sort() # Pick closest answer on the line
            results[q['text'].strip(" :")] = line_matches[0][1]
            
    return results

def run_milestone3():
    # 1. Load OCR results from Milestone 1
    if not os.path.exists("ocr_results.csv"):
        print("❌ Error: ocr_results.csv not found. Run main.py first!")
        return

    with open("ocr_results.csv", "r", encoding="utf-8") as f:
        ocr_data = list(csv.DictReader(f))

    if not os.path.exists(TARGET_FILE):
        print(f"❌ Error: {TARGET_FILE} not found.")
        return

    print(f"Extracting Key-Information from: {TARGET_FILE}...")
    preds, word_map = process_layout(TARGET_FILE, ocr_data)
    extracted_json = group_and_link(ocr_data, preds, word_map)

    # 2. Export to Structured Formats
    # CSV Export
    with open("extracted_data.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Field", "Value"])
        for key, value in sorted(extracted_json.items()):
            writer.writerow([key, value])
            print(f"{key:<25} -> {value}")

    # JSON Export
    with open("extracted_data.json", "w") as f:
        json.dump(extracted_json, f, indent=4)

    print(f"\n✅ Success! Data from {TARGET_FILE} saved to 'extracted_data.csv' and 'extracted_data.json'.")

if __name__ == "__main__":
    run_milestone3()