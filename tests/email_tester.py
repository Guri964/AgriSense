import argparse
import sys
import os
import time

# Add parent directory to path to import services
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services.email_service import EmailService

def test_email_alert(target_email: str):
    """
    Tests the AgriSense SMTP email module by simulating a critical risk detection.
    Requires SMTP_EMAIL and SMTP_PASSWORD in the .env file.
    Note: For Gmail, use an 'App Password', not your standard account password.
    """
    print(f"\n[+] Initializing Email Service...")
    
    email_service = EmailService()
    
    if not email_service.smtp_email or not email_service.smtp_password:
        print("[-] ERROR: Missing SMTP_EMAIL or SMTP_PASSWORD in .env file.")
        print("    Please set these variables and try again.")
        return

    # Simulate an Orchestrator Output with High Risk
    dummy_final_plan = {
        "overall_risk_level": "Critical",
        "detected_disease": "Wheat___Yellow_Rust",
        "confidence_score": 0.945,
        "weather_risk_score": 8,
        "weather_modifier": "Upgrade",
        "economic_decision": "TREAT",
        "roi_multiplier": 5.4,
        "treatment_advisory": ["Use Propiconazole", "Ensure drainage"],
        "climate_advisory": "High humidity will rapidly spread the rust.",
        "final_farmer_action_plan": [
            "1. Isolate the affected crops immediately.",
            "2. Apply Propiconazole 25 EC fungicide within 24 hours.",
            "3. Ensure the field has proper drainage as heavy rain is expected.",
            "4. Treating now costs ₹800/acre but saves ₹13,000/acre in yield.",
            "5. Monitor adjacent fields daily for early signs of yellowing."
        ]
    }

    session_id = f"test_session_{int(time.time())}"

    print(f"\n[+] Simulating Orchestrator Output...")
    print(f"    Disease: {dummy_final_plan['detected_disease']}")
    print(f"    Risk Level: {dummy_final_plan['overall_risk_level']}")
    
    print(f"\n[+] Dispatching Email to {target_email}...")
    
    success = email_service.send_alert(target_email, dummy_final_plan, session_id)
    
    if success:
        print(f"\n[✓] Email successfully sent to {target_email}!")
        print(f"    Please check your inbox (and spam folder).")
    else:
        print(f"\n[-] Failed to send email. Check console logs for errors.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test the AgriSense SMTP Email Alert module.")
    parser.add_argument("--email", type=str, required=True, help="The destination email address to send the test alert to.")
    
    args = parser.parse_args()
    test_email_alert(args.email)