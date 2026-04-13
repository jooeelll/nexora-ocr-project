from onnxtr.io import DocumentFile
from onnxtr.models import ocr_predictor
import os
import csv

# --- ONLY CHANGE THIS LINE ---
TARGET_FILE = "Quotation-4083.pdf" 
# -----------------------------

# 1. Load the predictor
model = ocr_predictor(det_arch='db_resnet50', reco_arch='crnn_vgg16_bn') 

# 2. Load the PDF
if not os.path.exists(TARGET_FILE):
    print(f"❌ Error: {TARGET_FILE} not found in this folder!")
else:
    doc = DocumentFile.from_pdf(TARGET_FILE)
    print(f"Scanning {TARGET_FILE}... (This may take a minute on the first run)")
    
    # 3. Perform OCR
    result = model(doc)

    # 4. Export to CSV
    with open("ocr_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Text", "Confidence", "Xmin", "Ymin", "Xmax", "Ymax"])

        for page in result.pages:
            for block in page.blocks:
                for line in block.lines:
                    for word in line.words:
                        (xmin, ymin), (xmax, ymax) = word.geometry
                        writer.writerow([
                            word.value,
                            round(float(word.confidence), 4),
                            round(float(xmin), 4),
                            round(float(ymin), 4),
                            round(float(xmax), 4),
                            round(float(ymax), 4)
                        ])

    print(f"✅ Success! OCR data for {TARGET_FILE} saved to 'ocr_results.csv'.")