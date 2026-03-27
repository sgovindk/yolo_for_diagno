"""
Risk Engine for Electrical Fault Assessment

Classifies detected faults into risk categories:
- HIGH_RISK: exposed_wire
- MEDIUM_RISK: burn_marks
- LOW_RISK: No critical faults detected
"""

from typing import List, Dict
from enum import Enum


class RiskLevel(Enum):
    """Risk classification levels"""
    HIGH_RISK = "HIGH_RISK"
    MEDIUM_RISK = "MEDIUM_RISK"
    LOW_RISK = "LOW_RISK"


class RuleEngine:
    """Risk assessment engine for electrical faults"""
    
    # Risk mapping for each fault type
    RISK_RULES = {
        "exposed_wire": RiskLevel.HIGH_RISK,
        "burn_marks": RiskLevel.MEDIUM_RISK,
    }
    
    # Confidence thresholds for risk levels
    CONFIDENCE_THRESHOLDS = {
        "exposed_wire": 0.6,      # High confidence threshold for critical faults
        "burn_marks": 0.5,         # Standard threshold for burn marks
    }
    
    @staticmethod
    def assess_risk(detections: List[Dict]) -> Dict:
        """
        Assess overall risk level based on detected faults
        
        Args:
            detections: List of detections from YOLO inference
                Format: [
                    {"label": "burn_marks", "confidence": 0.92},
                    {"label": "exposed_wire", "confidence": 0.88}
                ]
        
        Returns:
            Risk assessment dictionary with:
            {
                "risk_level": "HIGH_RISK",
                "primary_threat": "exposed_wire",
                "faults": [...],
                "total_faults": 2,
                "confidence_avg": 0.90
            }
        """
        
        if not detections:
            return {
                "risk_level": RiskLevel.LOW_RISK.value,
                "primary_threat": None,
                "faults": [],
                "total_faults": 0,
                "confidence_avg": 0.0,
                "recommendation": "No faults detected. Circuit appears safe."
            }
        
        # Determine highest risk level
        highest_risk = RiskLevel.LOW_RISK
        primary_threat = None
        filtered_detections = []
        
        for detection in detections:
            label = detection.get("label")
            confidence = detection.get("confidence", 0)
            
            # Get risk level for this fault
            fault_risk = RuleEngine.RISK_RULES.get(label, RiskLevel.LOW_RISK)
            
            # Check confidence threshold
            min_confidence = RuleEngine.CONFIDENCE_THRESHOLDS.get(label, 0.5)
            
            if confidence >= min_confidence:
                filtered_detections.append(detection)
                
                # Update highest risk
                if fault_risk.value == RiskLevel.HIGH_RISK.value:
                    highest_risk = RiskLevel.HIGH_RISK
                    if primary_threat is None:
                        primary_threat = label
                
                elif fault_risk.value == RiskLevel.MEDIUM_RISK.value:
                    if highest_risk != RiskLevel.HIGH_RISK:
                        highest_risk = RiskLevel.MEDIUM_RISK
                        if primary_threat is None:
                            primary_threat = label
        
        # Calculate average confidence
        if filtered_detections:
            avg_confidence = sum(d["confidence"] for d in filtered_detections) / len(filtered_detections)
        else:
            avg_confidence = 0.0
            highest_risk = RiskLevel.LOW_RISK
        
        # Generate recommendation
        recommendation = RuleEngine._get_recommendation(highest_risk, primary_threat)
        
        return {
            "risk_level": highest_risk.value,
            "primary_threat": primary_threat,
            "faults": filtered_detections,
            "total_faults": len(filtered_detections),
            "confidence_avg": round(avg_confidence, 4),
            "recommendation": recommendation
        }
    
    @staticmethod
    def _get_recommendation(risk_level: RiskLevel, threat: str = None) -> str:
        """Generate safety recommendation based on risk level"""
        
        recommendations = {
            RiskLevel.HIGH_RISK: (
                "⚠️  IMMEDIATE ACTION REQUIRED: Exposed wires detected. "
                "Risk of electrocution/short circuit. "
                "Turn off power immediately and repair before operation."
            ),
            RiskLevel.MEDIUM_RISK: (
                "⚠️  CAUTION: Burn marks/thermal damage detected. "
                "Inspect circuit carefully. "
                "Plan repair within next maintenance cycle."
            ),
            RiskLevel.LOW_RISK: (
                "✅ No critical faults detected. Circuit appears safe for operation."
            )
        }
        
        return recommendations.get(risk_level, "Unknown risk level")
    
    @staticmethod
    def batch_assess(batch_results: Dict) -> List[Dict]:
        """
        Assess risk for multiple images
        
        Args:
            batch_results: Dictionary mapping image paths to detections
        
        Returns:
            List of risk assessments for each image
        """
        
        assessments = []
        
        for image_path, detections in batch_results.items():
            assessment = RuleEngine.assess_risk(detections)
            assessment["image"] = image_path
            assessments.append(assessment)
        
        return assessments
    
    @staticmethod
    def get_risk_statistics(batch_assessments: List[Dict]) -> Dict:
        """
        Calculate statistics from batch assessments
        
        Args:
            batch_assessments: List of risk assessments
        
        Returns:
            Statistics dictionary
        """
        
        if not batch_assessments:
            return {
                "total_images": 0,
                "high_risk_count": 0,
                "medium_risk_count": 0,
                "low_risk_count": 0,
                "high_risk_percentage": 0.0,
            }
        
        total = len(batch_assessments)
        high_risk = sum(1 for a in batch_assessments if a["risk_level"] == RiskLevel.HIGH_RISK.value)
        medium_risk = sum(1 for a in batch_assessments if a["risk_level"] == RiskLevel.MEDIUM_RISK.value)
        low_risk = sum(1 for a in batch_assessments if a["risk_level"] == RiskLevel.LOW_RISK.value)
        
        return {
            "total_images": total,
            "high_risk_count": high_risk,
            "medium_risk_count": medium_risk,
            "low_risk_count": low_risk,
            "high_risk_percentage": round((high_risk / total) * 100, 2),
            "medium_risk_percentage": round((medium_risk / total) * 100, 2),
            "low_risk_percentage": round((low_risk / total) * 100, 2),
        }


if __name__ == "__main__":
    print("=" * 60)
    print("  Risk Assessment Engine Test")
    print("=" * 60)
    
    # Example 1: HIGH_RISK assessment
    print("\n🧪 Test 1: HIGH_RISK Detection\n")
    
    high_risk_detections = [
        {"label": "exposed_wire", "confidence": 0.95},
        {"label": "burn_marks", "confidence": 0.72}
    ]
    
    assessment = RuleEngine.assess_risk(high_risk_detections)
    print(f"Risk Level: {assessment['risk_level']}")
    print(f"Primary Threat: {assessment['primary_threat']}")
    print(f"Total Faults: {assessment['total_faults']}")
    print(f"Avg Confidence: {assessment['confidence_avg']}")
    print(f"Recommendation: {assessment['recommendation']}")
    
    # Example 2: MEDIUM_RISK assessment
    print("\n" + "=" * 60)
    print("🧪 Test 2: MEDIUM_RISK Detection\n")
    
    medium_risk_detections = [
        {"label": "burn_marks", "confidence": 0.87}
    ]
    
    assessment = RuleEngine.assess_risk(medium_risk_detections)
    print(f"Risk Level: {assessment['risk_level']}")
    print(f"Primary Threat: {assessment['primary_threat']}")
    print(f"Total Faults: {assessment['total_faults']}")
    print(f"Recommendation: {assessment['recommendation']}")
    
    # Example 3: LOW_RISK assessment
    print("\n" + "=" * 60)
    print("🧪 Test 3: LOW_RISK (No detections)\n")
    
    low_risk_detections = []
    
    assessment = RuleEngine.assess_risk(low_risk_detections)
    print(f"Risk Level: {assessment['risk_level']}")
    print(f"Total Faults: {assessment['total_faults']}")
    print(f"Recommendation: {assessment['recommendation']}")
    
    # Example 4: Batch assessment
    print("\n" + "=" * 60)
    print("🧪 Test 4: Batch Risk Assessment\n")
    
    batch_results = {
        "circuit1.jpg": [{"label": "exposed_wire", "confidence": 0.92}],
        "circuit2.jpg": [{"label": "burn_marks", "confidence": 0.85}],
        "circuit3.jpg": [],
    }
    
    batch_assessments = RuleEngine.batch_assess(batch_results)
    stats = RuleEngine.get_risk_statistics(batch_assessments)
    
    print(f"📊 Statistics:")
    print(f"   Total Images: {stats['total_images']}")
    print(f"   High Risk: {stats['high_risk_count']} ({stats['high_risk_percentage']}%)")
    print(f"   Medium Risk: {stats['medium_risk_count']} ({stats['medium_risk_percentage']}%)")
    print(f"   Low Risk: {stats['low_risk_count']} ({stats['low_risk_percentage']}%)")
