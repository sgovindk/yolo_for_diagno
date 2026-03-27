# DiagnosticPilot: YOLO Fault Detection Module

Complete YOLOv8 pipeline for detecting electrical circuit faults (burn marks, exposed wires, etc.) with structured output and risk assessment.

**Vision Module Only:** Image → YOLO Detection → Risk Classification → JSON Output

---

## 🎯 Features

- **2 Fault Classes:** burn_marks, exposed_wire
- **Mixed Dataset Support:** Automatic label normalization from multiple Kaggle datasets
- **YOLOv8n Model:** Lightweight nano model for edge deployment
- **Risk Assessment:** Automatic classification (HIGH_RISK, MEDIUM_RISK, LOW_RISK)
- **Multiple Export Formats:** ONNX, TFLite, PyTorch
- **FastAPI REST API:** Easy integration with other systems
- **Batch Processing:** Process multiple images efficiently

---

## 📦 Project Structure

```
yolo_for_diagno/
├── preprocess_dataset.py      # Label normalization & dataset merging
├── data.yaml                  # YOLO dataset configuration
├── train.py                   # YOLOv8 training script
├── inference.py               # Detection pipeline & model export
├── rule_engine.py             # Risk assessment engine
├── api.py                     # FastAPI server
├── requirements.txt           # Python dependencies
└── dataset/                   # (Created after preprocessing)
    ├── images/
    │   ├── train/
    │   └── val/
    └── labels/
        ├── train/
        └── val/
```

---

## 🚀 Quick Start

### 1. Setup Environment

```bash
pip install -r requirements.txt
```

### 2. Prepare Dataset (Label Mapping)

Edit `preprocess_dataset.py` and set your dataset paths:

```python
DATASET_DIRS = [
    "path/to/dataset1",
    "path/to/dataset2",
]
```

Run preprocessing:

```bash
python preprocess_dataset.py
```

This will:
- Normalize mixed label formats (burn, fire_damage, open_wire, etc.) → 2 classes
- Split data into train (70%), val (20%), test (10%)
- Create standardized YOLO format
- Generate `data.yaml`

### 3. Train Model

```bash
python train.py
```

Training parameters:
- Model: YOLOv8 Nano (lightweight)
- Epochs: 50
- Image size: 640
- Batch: 16
- Saves to: `runs/detect/circuit_detector/`

### 4. Run Inference

**Single Image:**
```python
from inference import FaultDetector

detector = FaultDetector()
detections = detector.detect_faults("circuit.jpg", conf=0.5)
# Returns: [{"label": "burn_marks", "confidence": 0.92}, ...]
```

**Batch Processing:**
```python
results = detector.batch_detect(
    "test_images/",
    conf=0.5,
    output_json="detections.json"
)
```

### 5. Risk Assessment

```python
from rule_engine import RuleEngine

detections = [
    {"label": "exposed_wire", "confidence": 0.95},
    {"label": "burn_marks", "confidence": 0.72}
]

assessment = RuleEngine.assess_risk(detections)
# Returns: {
#     "risk_level": "HIGH_RISK",
#     "primary_threat": "exposed_wire",
#     "total_faults": 2,
#     "recommendation": "IMMEDIATE ACTION REQUIRED..."
# }
```

### 6. Start FastAPI Server

```bash
python api.py
```

Server runs on `http://localhost:8000`

**API Documentation:** `http://localhost:8000/docs`

---

## 🌐 API Endpoints

### Health Check
```bash
GET /health
```

### Single Image Detection
```bash
POST /detect
Content-Type: multipart/form-data

file: <image_file>
```

**Response:**
```json
{
    "detections": [
        {"label": "burn_marks", "confidence": 0.92},
        {"label": "exposed_wire", "confidence": 0.88}
    ],
    "risk": "HIGH_RISK",
    "primary_threat": "exposed_wire",
    "recommendation": "IMMEDIATE ACTION REQUIRED...",
    "image_name": "circuit.jpg"
}
```

### Batch Detection
```bash
POST /detect-batch
Content-Type: multipart/form-data

files: <image_files...>
```

---

## 📊 Label Mapping

### Burn Marks Class (ID: 0)
Maps from: `burn`, `fire_damage`, `scorch`, `black_mark`, `thermal_damage`

### Exposed Wire Class (ID: 1)
Maps from: `open_wire`, `damaged_wire`, `cut_wire`, `bare_wire`, `loose_wire`

Any unmapped labels are ignored.

---

## ⚡ Risk Levels

| Risk Level | Trigger | Action |
|---|---|---|
| **HIGH_RISK** | exposed_wire detected | ⚠️ IMMEDIATE - Turn off power |
| **MEDIUM_RISK** | burn_marks detected | ⚠️ CAUTION - Plan repair |
| **LOW_RISK** | No critical faults | ✅ Safe to operate |

---

## 🔧 Model Export

Export trained model for different platforms:

```python
from inference import export_models

export_models("models/circuit_detector.pt")
# Generates: ONNX, TFLite, PyTorch versions
```

**Output formats:**
- ONNX: Cross-platform inference
- TFLite: Mobile/edge deployment
- PyTorch: Training continuation

---

## 📝 File Descriptions

### preprocess_dataset.py
Handles mixed dataset normalization:
- Reads labels in different formats
- Maps to 2 standard classes (0, 1)
- Merges datasets into unified structure
- Splits train/val/test (70/20/10)

**Usage:**
```bash
python preprocess_dataset.py
```

### train.py
YOLOv8 training pipeline:
- Loads pretrained `yolov8n.pt`
- Trains for 50 epochs
- Validates and prints metrics
- Exports to ONNX/TFLite

**Usage:**
```bash
python train.py
```

### inference.py
Inference engine with:
- `FaultDetector` class for predictions
- Batch processing support
- Model export utilities
- JSON output formatting

**Usage:**
```python
from inference import FaultDetector
detector = FaultDetector()
detections = detector.detect_faults("image.jpg")
```

### rule_engine.py
Risk assessment with:
- Automatic risk classification
- Confidence-based filtering
- Recommendation generation
- Batch statistics

**Usage:**
```python
from rule_engine import RuleEngine
assessment = RuleEngine.assess_risk(detections)
```

### api.py
FastAPI REST server:
- POST `/detect` - Single image
- POST `/detect-batch` - Multiple images
- GET `/health` - Status check
- GET `/stats` - Configuration

**Usage:**
```bash
python api.py
```

---

## 🧪 Testing

### Test Single Detection
```bash
python -c "
from inference import FaultDetector
detector = FaultDetector()
print(detector.detect_faults('test.jpg'))
"
```

### Test Risk Assessment
```bash
python rule_engine.py
```

### Test API
```bash
curl -X POST -F 'file=@circuit.jpg' http://localhost:8000/detect
```

---

## 📋 System Requirements

- Python 3.8+
- GPU recommended (CUDA 11.8+)
- 4GB RAM minimum
- 2GB disk space for models

---

## 🔍 Troubleshooting

**Model not found:**
```
Run train.py first to generate circuit_detector.pt
```

**Dataset errors:**
```
Check DATASET_DIRS paths in preprocess_dataset.py
Ensure image-label pairs exist
```

**CUDA errors:**
```
CPU fallback will activate automatically
Training will be slower but work without GPU
```

---

## 📌 Notes

- **Vision-only module** - No LLM or cloud integration
- **Offline capable** - All inference local
- **Beginner-friendly** - Simple modular code
- **Production-ready** - FastAPI with CORS support

---

## 🎯 Status

✅ Preprocessing pipeline  
✅ Training script  
✅ Inference engine  
✅ Risk assessment  
✅ FastAPI server  
✅ Export formats  

*Ready for deployment*