"""
Inference Pipeline for Electrical Fault Detection

Provides functions for:
- Loading trained model
- Running inference on images
- Exporting models to ONNX/TFLite
- Returning detections in structured JSON format
"""

from ultralytics import YOLO
from pathlib import Path
import json
from PIL import Image
import os


class FaultDetector:
    """Handles model loading and inference for fault detection"""
    
    def __init__(self, model_path="models/circuit_detector.pt"):
        """
        Initialize detector with trained model
        
        Args:
            model_path: Path to trained YOLO model
        """
        self.model_path = model_path
        self.model = None
        self.conf_threshold = 0.5
        
        self.class_names = {
            0: "burn_marks",
            1: "exposed_wire"
        }
        
        self._load_model()
    
    def _load_model(self):
        """Load YOLO model from disk"""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(
                f"Model not found at {self.model_path}\n"
                "Please train the model first using train.py"
            )
        
        print(f"📦 Loading model from {self.model_path}...")
        self.model = YOLO(self.model_path)
        print("✅ Model loaded successfully")
    
    def detect_faults(self, image_path, conf=0.5):
        """
        Run inference on image and detect faults
        
        Args:
            image_path: Path to input image
            conf: Confidence threshold (0-1)
        
        Returns:
            List of detections in format:
            [
                {"label": "burn_marks", "confidence": 0.92},
                {"label": "exposed_wire", "confidence": 0.88}
            ]
        """
        
        # Validate image path
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        # Validate image format
        valid_formats = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
        if Path(image_path).suffix.lower() not in valid_formats:
            raise ValueError(f"Unsupported image format: {Path(image_path).suffix}")
        
        print(f"🔍 Analyzing image: {image_path}")
        
        # Run inference
        results = self.model.predict(
            source=image_path,
            conf=conf,
            verbose=False,
            save=False,
        )
        
        detections = []
        
        # Process results
        for result in results:
            if result.boxes is not None and len(result.boxes) > 0:
                for box in result.boxes:
                    class_id = int(box.cls[0].item())
                    confidence = float(box.conf[0].item())
                    label = self.class_names.get(class_id, "unknown")
                    
                    detection = {
                        "label": label,
                        "confidence": round(confidence, 4)
                    }
                    detections.append(detection)
        
        # Sort by confidence (highest first)
        detections = sorted(
            detections,
            key=lambda x: x["confidence"],
            reverse=True
        )
        
        return detections
    
    def batch_detect(self, image_dir, conf=0.5, output_json=None):
        """
        Run inference on all images in directory
        
        Args:
            image_dir: Directory containing images
            conf: Confidence threshold
            output_json: Optional path to save results as JSON
        
        Returns:
            Dictionary mapping image paths to detections
        """
        
        results = {}
        image_dir_path = Path(image_dir)
        
        if not image_dir_path.exists():
            raise FileNotFoundError(f"Directory not found: {image_dir}")
        
        # Find all images
        image_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.webp']:
            image_files.extend(image_dir_path.glob(f"**/{ext}"))
            image_files.extend(image_dir_path.glob(f"**/{ext.upper()}"))
        
        image_files = list(set(image_files))  # Remove duplicates
        
        if not image_files:
            print(f"⚠️  No images found in {image_dir}")
            return results
        
        print(f"📁 Processing {len(image_files)} images from {image_dir}\n")
        
        for idx, img_path in enumerate(sorted(image_files), 1):
            try:
                detections = self.detect_faults(str(img_path), conf=conf)
                results[str(img_path)] = detections
                print(f"   [{idx}/{len(image_files)}] {img_path.name}: {len(detections)} faults detected")
            except Exception as e:
                print(f"   [{idx}/{len(image_files)}] ❌ Error processing {img_path.name}: {e}")
                results[str(img_path)] = []
        
        # Save to JSON if requested
        if output_json:
            with open(output_json, 'w') as f:
                json.dump(results, f, indent=2)
            print(f"\n✅ Results saved to {output_json}")
        
        return results


def export_models(model_path="models/circuit_detector.pt"):
    """
    Export trained model to ONNX and TFLite formats
    
    Args:
        model_path: Path to trained YOLO model
    """
    
    if not os.path.exists(model_path):
        print(f"❌ Model not found at {model_path}")
        return
    
    print(f"🔧 Loading model from {model_path}...")
    model = YOLO(model_path)
    
    export_dir = "models"
    os.makedirs(export_dir, exist_ok=True)
    
    # Export to ONNX
    print("\n📦 Exporting to ONNX format...")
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
    
    print("\n✅ Model export complete")


if __name__ == "__main__":
    print("=" * 60)
    print("  Fault Detection Inference")
    print("=" * 60)
    
    # Example 1: Single image detection
    print("\n📸 Example 1: Single Image Detection\n")
    
    try:
        detector = FaultDetector()
        
        # Test with a sample image (replace with your image)
        test_image = "test_image.jpg"
        
        if os.path.exists(test_image):
            detections = detector.detect_faults(test_image, conf=0.5)
            
            print(f"\n✅ Detections for {test_image}:")
            print(json.dumps(detections, indent=2))
        else:
            print(f"⚠️  Test image not found: {test_image}")
            print("   Place an image named 'test_image.jpg' in the current directory")
    
    except Exception as e:
        print(f"❌ Error: {e}")
    
    # Example 2: Batch detection
    print("\n" + "=" * 60)
    print("📁 Example 2: Batch Image Detection\n")
    
    test_dir = "test_images"
    if os.path.exists(test_dir):
        try:
            results = detector.batch_detect(
                test_dir,
                conf=0.5,
                output_json="detections.json"
            )
            print(f"\n✅ Batch detection complete: {len(results)} images processed")
        except Exception as e:
            print(f"❌ Error: {e}")
    else:
        print(f"ℹ️  Test directory not found: {test_dir}")
        print("   Create a 'test_images' directory with sample images to test batch detection")
