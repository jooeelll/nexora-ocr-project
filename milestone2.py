import os
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
from PIL import Image
import fitz
import json
import csv

# --- CONFIGURATION ---
TARGET_FILE = "Quotation-4083.pdf" 
# ---------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models", "layoutlmv3")

funsd_labels = {
    "0": "Other", "1": "HEADER", "2": "HEADER",
    "3": "QUESTION (Label)", "4": "QUESTION (Label)",
    "5": "ANSWER (Value)", "6": "ANSWER (Value)"
}

tokenizer = Tokenizer.from_file(os.path.join(MODEL_DIR, "tokenizer.json"))
session = ort.InferenceSession(os.path.join(MODEL_DIR, "model.onnx"), providers=['CPUExecutionProvider'])

def process_layout(pdf_path, ocr_results):
    """Performs precise multimodal layout analysis with token-word alignment."""
    # 1. Image Prep
    doc = fitz.open(pdf_path)
    page = doc.load_page(0)
    pix = page.get_pixmap()
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples).resize((224, 224))
    
    # Normalize for LayoutLMv3 patches
    pixel_values = (np.array(img).astype(np.float32).transpose(2, 0, 1) / 255.0 - 0.5) / 0.5
    pixel_values = np.expand_dims(pixel_values, axis=0)

    # 2. Token-to-Word Alignment
    words = [row['Text'] for row in ocr_results]
    encoding = tokenizer.encode(words, is_pretokenized=True)
    token_ids = encoding.ids
    word_map = encoding.word_ids # Maps tokens back to original word indices

    final_input_ids = []
    final_bbox = []

    for i, t_id in enumerate(token_ids):
        if len(final_input_ids) >= 512: break
        
        word_idx = word_map[i]
        if word_idx is not None:
            # Word was split into tokens; repeat the box for each token
            row = ocr_results[word_idx]
            final_input_ids.append(t_id)
            final_bbox.append([
                int(float(row['Xmin']) * 1000), int(float(row['Ymin']) * 1000),
                int(float(row['Xmax']) * 1000), int(float(row['Ymax']) * 1000)
            ])
        else:
            # Handle special tokens ([CLS], [SEP])
            final_input_ids.append(t_id)
            final_bbox.append([0, 0, 0, 0])

    # 3. Strict 512-Length Padding
    actual_len = len(final_input_ids)
    input_ids = np.zeros((1, 512), dtype=np.int64)
    bbox_input = np.zeros((1, 512, 4), dtype=np.int64)
    attention_mask = np.zeros((1, 512), dtype=np.int64)

    input_ids[0, :actual_len] = final_input_ids
    bbox_input[0, :actual_len] = final_bbox
    attention_mask[0, :actual_len] = 1

    # 4. Run Inference
    outputs = session.run(None, {
        "input_ids": input_ids,
        "bbox": bbox_input,
        "attention_mask": attention_mask,
        "pixel_values": pixel_values
    })
    
    return np.argmax(outputs[0], axis=-1)

def run_extraction():
    csv_path = os.path.join(BASE_DIR, "ocr_results.csv")
    if not os.path.exists(csv_path):
        print(f"❌ Error: {csv_path} not found. Run main.py first!")
        return

    ocr_data = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader: ocr_data.append(row)

    if not os.path.exists(TARGET_FILE):
        print(f"❌ Error: {TARGET_FILE} not found.")
        return

    print(f"Analyzing labels for: {TARGET_FILE}...")
    predictions = process_layout(TARGET_FILE, ocr_data)

    print(f"\n{'TEXT':<25} | {'LAYOUT LABEL':<15}")
    print("-" * 45)
    for i, row in enumerate(ocr_data[:512]):
        label_id = str(predictions[0][i])
        label_name = funsd_labels.get(label_id, "Unknown")
        print(f"{row['Text']:<25} | {label_name:<15}")

if __name__ == "__main__":
    run_extraction()