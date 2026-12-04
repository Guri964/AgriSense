import os
import sys
import argparse

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services.pdf_service import generate_report

def create_mock_heatmap(image_path: str):
    """Creates a temporary dummy image to test PDF embedding."""
    try:
        from PIL import Image
        os.makedirs(os.path.dirname(image_path), exist_ok=True)
        if not os.path.exists(image_path):
            img = Image.new('RGB', (300, 300), color='red')
            img.save(image_path)
    except ImportError:
        print("Pillow not installed, skipping mock image generation.")

def test_pdf_generation():
    print("\n[+] Initializing PDF Generator Test...")
    
    session_id = "test_run_999"
    mock_image_path = os.path.join("static", "uploads", f"heatmap_{session_id}.jpg")
    create_mock_heatmap(mock_image_path)

    # Mock Orchestrator Output containing all required sections
    mock_final_plan = {
        "location": "Rewari, Haryana",
        "crop": "Tomato",
        "overall_risk_level": "Critical",
        "detected_disease": "Tomato_Late_blight",
        "confidence_score": 0.945,
        "weather_risk_score": 8,
        "weather_modifier": "Upgrade",
        "climate_advisory": "High humidity (88%) will accelerate spore germination.",
        "economic_decision": "TREAT",
        "roi_multiplier": 5.4,
        "treatment_advisory": ["Use organic neem oil initially", "Apply Copper fungicide"],
        "final_farmer_action_plan": [
            "1. Isolate the affected tomato plants immediately.",
            "2. Apply Copper fungicide within 24 hours.",
            "3. Ensure the field has proper drainage as heavy rain is expected.",
            "4. Treating now costs ₹800/acre but saves ₹13,000/acre in yield.",
            "5. Monitor adjacent fields daily for early signs of yellowing."
        ],
        "raw_agent_outputs": {
            "detection": {
                "heatmap_path": mock_image_path
            },
            "market": {
                "mandi_price_current": "₹1950 / quintal",
                "treatment_cost_per_acre": "₹1200"
            }
        }
    }

    print("[+] Generating PDF Report...")
    result = generate_report(session_id, mock_final_plan)

    if result.get("pdf_path"):
        print(f"\n[✓] Success! PDF created at:")
        print(f"    Path: {result['pdf_path']}")
        print(f"    URL:  {result['download_url']}")
    else:
        print(f"\n[-] Failed to generate PDF: {result.get('error')}")

if __name__ == "__main__":
    test_pdf_generation()