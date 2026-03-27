"""
FastAPI Application for Electrical Fault Detection

REST API endpoint for:
- Image upload and fault detection
- Risk assessment
- Batch processing
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import os
import tempfile
from pathlib import Path
import json

from inference import FaultDetector
from rule_engine import RuleEngine

# Initialize FastAPI app
app = FastAPI(
    title="DiagnosticPilot Vision Module",
    description="YOLO-based electrical fault detection API",
    version="1.0.0"
)

# Add CORS middleware for cross-origin requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global detector instance
detector = None


@app.on_event("startup")
async def startup_event():
    """Initialize detector on app startup"""
    global detector
    try:
        detector = FaultDetector()
        print("✅ Detector initialized")
    except Exception as e:
        print(f"❌ Failed to initialize detector: {e}")
        raise


@app.get("/health")
async def health_check():
    """
    Health check endpoint
    
    Returns:
        Status of the API
    """
    return {
        "status": "healthy",
        "model": "YOLOv8n",
        "classes": ["burn_marks", "exposed_wire"]
    }


@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    """
    Detect electrical faults in uploaded image
    
    Args:
        file: Image file (jpg, jpeg, png, bmp, webp)
    
    Returns:
        {
            "detections": [
                {"label": "burn_marks", "confidence": 0.92},
                {"label": "exposed_wire", "confidence": 0.88}
            ],
            "risk": "HIGH_RISK",
            "recommendation": "...",
            "image_name": "circuit.jpg"
        }
    """
    
    if detector is None:
        raise HTTPException(status_code=500, detail="Detector not initialized")
    
    # Validate file type
    valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
    file_ext = Path(file.filename).suffix.lower()
    
    if file_ext not in valid_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type. Supported: {', '.join(valid_extensions)}"
        )
    
    try:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(
            suffix=file_ext,
            delete=False
        ) as tmp_file:
            content = await file.read()
            tmp_file.write(content)
            tmp_path = tmp_file.name
        
        # Run inference
        detections = detector.detect_faults(tmp_path, conf=0.5)
        
        # Assess risk
        risk_assessment = RuleEngine.assess_risk(detections)
        
        # Clean up temp file
        os.unlink(tmp_path)
        
        return {
            "detections": risk_assessment["faults"],
            "risk": risk_assessment["risk_level"],
            "primary_threat": risk_assessment["primary_threat"],
            "total_faults": risk_assessment["total_faults"],
            "confidence_avg": risk_assessment["confidence_avg"],
            "recommendation": risk_assessment["recommendation"],
            "image_name": file.filename
        }
    
    except Exception as e:
        # Clean up if error occurs
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/detect-batch")
async def detect_batch(files: list = File(...)):
    """
    Detect faults in multiple images
    
    Args:
        files: List of image files
    
    Returns:
        List of detection results for each image
    """
    
    if detector is None:
        raise HTTPException(status_code=500, detail="Detector not initialized")
    
    results = []
    temp_files = []
    
    try:
        for file in files:
            # Validate file type
            file_ext = Path(file.filename).suffix.lower()
            valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
            
            if file_ext not in valid_extensions:
                results.append({
                    "image_name": file.filename,
                    "error": f"Invalid file type. Supported: {', '.join(valid_extensions)}"
                })
                continue
            
            try:
                # Save temporarily
                with tempfile.NamedTemporaryFile(
                    suffix=file_ext,
                    delete=False
                ) as tmp_file:
                    content = await file.read()
                    tmp_file.write(content)
                    tmp_path = tmp_file.name
                    temp_files.append(tmp_path)
                
                # Run inference
                detections = detector.detect_faults(tmp_path, conf=0.5)
                
                # Assess risk
                risk_assessment = RuleEngine.assess_risk(detections)
                
                results.append({
                    "image_name": file.filename,
                    "detections": risk_assessment["faults"],
                    "risk": risk_assessment["risk_level"],
                    "primary_threat": risk_assessment["primary_threat"],
                    "total_faults": risk_assessment["total_faults"],
                    "recommendation": risk_assessment["recommendation"],
                })
            
            except Exception as e:
                results.append({
                    "image_name": file.filename,
                    "error": str(e)
                })
        
        # Calculate batch statistics
        valid_results = [r for r in results if "error" not in r]
        assessments = [
            {
                "risk_level": r["risk"],
                "image": r["image_name"]
            }
            for r in valid_results
        ]
        
        stats = RuleEngine.get_risk_statistics(assessments) if assessments else {}
        
        return {
            "total_images": len(results),
            "processed": len(valid_results),
            "failed": len(results) - len(valid_results),
            "results": results,
            "statistics": stats
        }
    
    finally:
        # Clean up all temp files
        for tmp_path in temp_files:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)


@app.get("/stats")
async def get_stats():
    """
    Get API statistics and configuration
    
    Returns:
        API configuration and stats
    """
    return {
        "api_version": "1.0.0",
        "model": "YOLOv8 Nano",
        "classes": {
            0: "burn_marks",
            1: "exposed_wire"
        },
        "risk_levels": ["HIGH_RISK", "MEDIUM_RISK", "LOW_RISK"],
        "confidence_threshold": 0.5,
        "endpoints": [
            "/health",
            "/detect",
            "/detect-batch",
            "/stats",
            "/docs",
            "/redoc"
        ]
    }


@app.get("/")
async def root():
    """Root endpoint with API documentation"""
    return {
        "name": "DiagnosticPilot Vision Module",
        "description": "YOLO-based electrical fault detection API",
        "version": "1.0.0",
        "endpoints": {
            "health_check": "/health",
            "single_image_detection": "POST /detect",
            "batch_detection": "POST /detect-batch",
            "statistics": "/stats",
            "documentation": "/docs",
            "openapi_schema": "/openapi.json"
        }
    }


if __name__ == "__main__":
    print("=" * 60)
    print("  FastAPI Fault Detection Server")
    print("=" * 60)
    print("\n🚀 Starting server...\n")
    print("📖 API Documentation: http://localhost:8000/docs")
    print("📖 ReDoc: http://localhost:8000/redoc\n")
    print("=" * 60)
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )
