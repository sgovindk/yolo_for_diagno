"""
YOLOv8 Training Script for Electrical Fault Detection

Trains YOLOv8n model to detect:
- burn_marks
- exposed_wire

Exports model in ONNX and TFLite formats for inference.
"""

import os

# Windows stability: avoid DataLoader pin-memory thread crashes
# Must be set before importing ultralytics.
if os.name == "nt":
    os.environ["PIN_MEMORY"] = "False"

from ultralytics import YOLO


def train_model():
    """Train YOLOv8n on electrical fault dataset"""
    
    print("🚀 Starting YOLOv8n training...\n")
    
    # Load pretrained YOLOv8n model
    model = YOLO('yolov8n.pt')
    
    print("✅ Loaded pretrained YOLOv8n model")
    print("📊 Training parameters:")
    print("   - Epochs: 50")
    print("   - Image size: 640")
    print("   - Batch size: 16")
    print("   - Model: YOLOv8 Nano\n")
    
    # Windows DataLoader stability fix:
    # "Pin memory thread exited unexpectedly" / shared event errors are commonly caused
    # by multiprocessing + pinned memory on some Windows setups.
    workers = 0 if os.name == "nt" else 4
    print(f"   - DataLoader workers: {workers}")
    print(f"   - PIN_MEMORY: {os.environ.get('PIN_MEMORY', 'True')}")

    # Train the model
    results = model.train(
        data='data.yaml',           # Dataset config
        epochs=50,                  # Number of epochs
        imgsz=640,                  # Image size
        batch=16,                   # Batch size
        workers=workers,            # DataLoader workers (Windows-safe)
        patience=10,                # Early stopping patience
        device=0,                   # GPU device (0 for first GPU, or CPU if no GPU)
        project='runs/detect',      # Project directory
        name='circuit_detector',    # Model name
        save=True,                  # Save checkpoints
        plots=True,                 # Generate plots
        mosaic=1.0,                 # Mosaic augmentation
        degrees=10.0,               # Rotation augmentation
        hsv_h=0.015,                # HSV-Hue augmentation
        hsv_s=0.7,                  # HSV-Saturation augmentation
        hsv_v=0.4,                  # HSV-Value augmentation
    )
    
    print("\n✅ Training complete!")
    
    # Evaluate model
    print("\n📊 Evaluating model...\n")
    metrics = model.val()
    
    print("\n📈 Validation Results:")
    print(f"   - mAP50: {metrics.box.map50:.4f}")
    print(f"   - mAP50-95: {metrics.box.map:.4f}")
    print(f"   - Precision: {metrics.box.mp:.4f}")
    print(f"   - Recall: {metrics.box.mr:.4f}")
    
    return model, results, metrics


def export_model(model):
    """Export trained model to ONNX and TFLite formats"""
    
    print("\n🔧 Exporting model...\n")
    
    export_dir = "models"
    os.makedirs(export_dir, exist_ok=True)
    
    # Export to ONNX
    print("📦 Exporting to ONNX format...")
    try:
        onnx_path = model.export(
            format='onnx',
            imgsz=640,
            half=False,
            dynamic=False,
        )
        print(f"✅ ONNX model saved: {onnx_path}")
    except Exception as e:
        print(f"⚠️  ONNX export failed: {e}")
    
    # Export to TFLite
    print("\n📦 Exporting to TFLite format...")
    try:
        tflite_path = model.export(
            format='tflite',
            imgsz=640,
            half=True,
        )
        print(f"✅ TFLite model saved: {tflite_path}")
    except Exception as e:
        print(f"⚠️  TFLite export failed: {e}")
    
    # Save PyTorch model for inference
    print("\n📦 Saving PyTorch model...")
    pytorch_path = f"{export_dir}/circuit_detector.pt"
    model.save(pytorch_path)
    print(f"✅ PyTorch model saved: {pytorch_path}")


if __name__ == "__main__":
    print("=" * 60)
    print("  YOLO Fault Detection Training Pipeline")
    print("=" * 60)
    
    # Check if dataset exists
    if not os.path.exists('data.yaml'):
        print("\n❌ Error: data.yaml not found!")
        print("Please run preprocess_dataset.py first to prepare your dataset.")
        exit(1)
    
    if not os.path.exists('dataset'):
        print("\n❌ Error: dataset/ directory not found!")
        print("Please run preprocess_dataset.py first to prepare your dataset.")
        exit(1)
    
    print("\n✅ Dataset configuration found!")
    
    # Train model
    model, results, metrics = train_model()
    
    # Export model
    export_model(model)
    
    print("\n" + "=" * 60)
    print("  🎉 Training and export complete!")
    print("=" * 60)
    print("\n📁 Check runs/detect/circuit_detector/ for detailed results")
    print("📁 Check models/ for exported models")
