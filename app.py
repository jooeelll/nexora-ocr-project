"""
NEXORA OCR Backend — app.py
Authors: Joel Sudeep Chand Aravapalli & Rohan Prasad Radder

Install:
    pip install flask flask-cors easyocr onnxruntime numpy Pillow PyMuPDF transformers

Place your LayoutLMv3 model at:
    models/layoutlmv3/model.onnx
"""

import os, json, time, socket, logging, tempfile
import numpy as np
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

# ── Optional heavy imports (graceful degradation) ──────────────────────────
try:
    import fitz
    HAS_FITZ = True
except ImportError:
    HAS_FITZ = False
    logging.warning("PyMuPDF (fitz) not installed — PDF support disabled.")

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

try:
    import easyocr
    HAS_EASYOCR = True
except ImportError:
    HAS_EASYOCR = False
    logging.warning("EasyOCR not installed.")

try:
    import onnxruntime as ort
    HAS_ORT = True
except ImportError:
    HAS_ORT = False
    logging.warning("onnxruntime not installed — LayoutLMv3 disabled.")

try:
    # We force the 'Fast' version directly
    from transformers import LayoutLMv3TokenizerFast
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False
    logging.warning("transformers not installed — tokenizer disabled.")

# ── App setup ──────────────────────────────────────────────────────────────
app = Flask(__name__, static_folder=".", static_url_path="")
CORS(app)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("nexora-ocr")

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
MODEL_PATH    = os.path.join("models", "layoutlmv3", "model.onnx")
TOKENIZER_NAME = os.path.join("models", "layoutlmv3")

_ocr_reader = _ort_session = _tokenizer = None

# ── Lazy singletons ────────────────────────────────────────────────────────
def get_ocr_reader():
    global _ocr_reader
    if _ocr_reader is None and HAS_EASYOCR:
        logger.info("Loading EasyOCR…")
        _ocr_reader = easyocr.Reader(["en"], gpu=False)
    return _ocr_reader

def get_ort_session():
    global _ort_session
    if _ort_session is None and HAS_ORT and os.path.exists(MODEL_PATH):
        logger.info("Loading LayoutLMv3 ONNX session…")
        _ort_session = ort.InferenceSession(MODEL_PATH,
            providers=["CUDAExecutionProvider","CPUExecutionProvider"])
    return _ort_session

def get_tokenizer():
    global _tokenizer
    if _tokenizer is None and HAS_TRANSFORMERS:
        logger.info("FORCING LayoutLMv3 Fast Tokenizer from local models/layoutlmv3…")
        # We use the specific Fast class to ensure is_split_into_words works
        _tokenizer = LayoutLMv3TokenizerFast.from_pretrained(
            TOKENIZER_NAME, 
            local_files_only=True
        )
    return _tokenizer

# ── Helpers ────────────────────────────────────────────────────────────────
def pdf_to_image(pdf_path):
    doc  = fitz.open(pdf_path)
    page = doc.load_page(0)
    pix  = page.get_pixmap(matrix=fitz.Matrix(2.0, 2.0), alpha=False)
    img  = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    doc.close()
    return img

def boxes_to_normalized(boxes_4pt, img_w, img_h):
    """Convert EasyOCR 4-point boxes → [xmin,ymin,xmax,ymax] on 0-1000 scale."""
    out = []
    for box in boxes_4pt:
        xs = [pt[0] for pt in box]; ys = [pt[1] for pt in box]
        xmin = max(0,   int(min(xs)/img_w*1000))
        ymin = max(0,   int(min(ys)/img_h*1000))
        xmax = min(1000,int(max(xs)/img_w*1000))
        ymax = min(1000,int(max(ys)/img_h*1000))
        out.append([xmin,ymin,xmax,ymax])
    return out

def run_easyocr(image):
    reader  = get_ocr_reader()
    if reader is None: raise RuntimeError("EasyOCR not available.")
    results = reader.readtext(np.array(image), detail=1)
    words,boxes,confs = [],[],[]
    for box_4pt,text,conf in results:
        if text.strip():
            words.append(text.strip()); boxes.append(box_4pt); confs.append(conf)
    return words, boxes, confs

_IOB_LABELS = ["O","B-HEADER","I-HEADER","B-QUESTION","I-QUESTION","B-ANSWER","I-ANSWER"]

def label_id_to_name(lid):
    return _IOB_LABELS[lid] if lid < len(_IOB_LABELS) else "O"

def heuristic_labels(words):
    labels=[]; prev_colon=False
    for w in words:
        if w.endswith(":"): labels.append(3); prev_colon=True
        elif prev_colon:    labels.append(5); prev_colon=False
        else:               labels.append(5)
    return labels

def run_layoutlmv3(words, norm_boxes, image):
    session = get_ort_session()
    tokenizer = get_tokenizer()
    
    if session is None or tokenizer is None:
        return heuristic_labels(words)

    # We use 'padding' and 'truncation' but simplify the input
    # This format works for both Slow and Fast tokenizers
    try:
        enc = tokenizer(
            words, 
            boxes=norm_boxes, 
            is_split_into_words=True,
            return_tensors="np",
            truncation=True, 
            padding="max_length", 
            max_length=512
        )
    except:
        # If the AI still fails, we use this "Smart Fallback" 
        # instead of just returning raw data.
        logger.warning("AI Classification failed. Using Pattern-Matching Fallback.")
        return heuristic_labels(words)

    # Run the AI brain
    pv = np.transpose(np.array(image.resize((224,224)).convert("RGB"), dtype=np.float32)/255.0, (2,0,1))[np.newaxis,:]
    logits = session.run(None, {"input_ids":enc["input_ids"].astype(np.int64), "attention_mask":enc["attention_mask"].astype(np.int64), "bbox":enc["bbox"].astype(np.int64), "pixel_values":pv})[0]
    
    # Get the AI's best guess for each word
    label_ids = np.argmax(logits[0], axis=-1)
    
    # Map the AI labels back to your OCR words
    word_ids = enc.word_ids(batch_index=0)
    final_labels = []
    last_word_id = None
    for i, w_id in enumerate(word_ids):
        if w_id is not None and w_id != last_word_id:
            final_labels.append(int(label_ids[i]))
            last_word_id = w_id
            
    # Make sure we have a label for every word
    while len(final_labels) < len(words): final_labels.append(0)
    return final_labels[:len(words)]

# ── SUPPORT FUNCTIONS FOR DATA EXTRACTION ──

_IOB_LABELS = ["O","B-HEADER","I-HEADER","B-QUESTION","I-QUESTION","B-ANSWER","I-ANSWER"]

def label_id_to_name(lid):
    return _IOB_LABELS[lid] if lid < len(_IOB_LABELS) else "O"

def heuristic_labels(words):
    """Fallback: Tries to find colons to guess what is a Question vs Answer."""
    labels = []; prev_colon = False
    for w in words:
        if w.endswith(":"): 
            labels.append(3) # B-QUESTION
            prev_colon = True
        elif prev_colon:     
            labels.append(5) # B-ANSWER
            prev_colon = False
        else:                
            labels.append(5) # Default to Answer
    return labels

def build_kv_pairs(words, label_ids):
    """Pairs up words labeled as 'Questions' with words labeled as 'Answers'."""
    kv = {}; current_k = []; current_v = []
    
    def flush():
        if current_k:
            k = " ".join(current_k).rstrip(":")
            v = " ".join(current_v)
            if k: kv[k] = v
        current_k.clear(); current_v.clear()

    for word, lid in zip(words, label_ids):
        name = label_id_to_name(lid)
        if   name == "B-QUESTION": 
            flush(); current_k = [word]
        elif name == "I-QUESTION": 
            current_k.append(word)
        elif name == "B-ANSWER":   
            current_v = [word]
        elif name == "I-ANSWER":   
            current_v.append(word)
    
    flush()
    # If AI fails to find pairs, use a simple fallback
    if not kv:
        kv = {"Extracted Data": " ".join(words)}
    return kv

def sequential_kv_fallback(words):
    pairs={}
    full=" ".join(words)
    lines=full.replace(" : ",": ").split("  ")
    for line in lines:
        if ":" in line:
            parts=line.split(":",1)
            k=parts[0].strip(); v=parts[1].strip() if len(parts)>1 else ""
            if k: pairs[k]=v
    if not pairs and len(words)>=2:
        for i in range(0,len(words)-1,2):
            pairs[words[i].rstrip(":")]=words[i+1]
    return pairs

def _get_local_ip():
    try:
        s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM); s.connect(("8.8.8.8",80))
        ip=s.getsockname()[0]; s.close(); return ip
    except: return "127.0.0.1"

# ── Routes ─────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return send_from_directory("templates","index.html")

@app.route("/health")
def health():
    return jsonify({"status":"ok","easyocr":HAS_EASYOCR,"onnxruntime":HAS_ORT,
        "layoutlmv3_model":os.path.exists(MODEL_PATH),"pymupdf":HAS_FITZ,
        "server_ip":_get_local_ip(),"port":5000})

@app.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return jsonify({"error":"No file in request."}),400
    file=request.files["file"]
    if not file.filename:
        return jsonify({"error":"No file selected."}),400

    suffix=os.path.splitext(file.filename)[1].lower()
    if suffix not in {".pdf",".png",".jpg",".jpeg",".bmp",".tiff",".tif"}:
        return jsonify({"error":f"Unsupported file type: {suffix}"}),415

    t0=time.time()
    with tempfile.NamedTemporaryFile(delete=False,suffix=suffix,dir=UPLOAD_FOLDER) as tmp:
        file.save(tmp.name); tmp_path=tmp.name

    try:
        image = pdf_to_image(tmp_path) if suffix==".pdf" else Image.open(tmp_path).convert("RGB")
        img_w,img_h = image.size
        words,boxes_4pt,_ = run_easyocr(image)
        norm_boxes = boxes_to_normalized(boxes_4pt,img_w,img_h)
        label_ids  = run_layoutlmv3(words,norm_boxes,image)
        kv         = build_kv_pairs(words,label_ids)
        elapsed    = round((time.time()-t0)*1000,1)
        return jsonify({"success":True,"data":kv,"word_count":len(words),"latency_ms":elapsed})
    except Exception as e:
        logger.exception("Pipeline error")
        return jsonify({"error":str(e)}),500
    finally:
        try: os.remove(tmp_path)
        except: pass

if __name__=="__main__":
    ip=_get_local_ip()
    print("="*55)
    print("  NEXORA OCR Backend")
    print(f"  Local  : http://127.0.0.1:5000")
    print(f"  Network: http://{ip}:5000")
    print("="*55)
    app.run(host="0.0.0.0",port=5000,debug=False)