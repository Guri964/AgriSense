import os
import sys
import json

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from services.database_service import DatabaseService

def test_database_layer():
    print("="*60)
    print("  AgriSense SQLite Database Tester")
    print("="*60)

    # Use a test database to prevent overwriting production data
    db = DatabaseService(db_name="test_agrisense.db")
    print("[✓] Database initialized/connected successfully.")

    # 1. Test User Creation
    email = "test_farmer@example.com"
    user_id = db.create_user("test_farmer", email, "hashed_pwd123", "Rewari, Haryana")
    
    if user_id == -1:
        # User already exists in test DB, fetch them
        user = db.get_user_by_email(email)
        user_id = user["id"]
        print(f"[✓] Retrieved existing user: {email} (ID: {user_id})")
    else:
        print(f"[✓] Created new user: {email} (ID: {user_id})")

    # 2. Test Session Creation
    # Inject "overall_risk_level" into the disease_result JSON
    dummy_disease = json.dumps({
        "disease_class": "Tomato_Late_blight", 
        "confidence": 0.95, 
        "overall_risk_level": "High"
    })
    
    dummy_weather = json.dumps({"weather_risk_score": 8})
    
    # Simulating plain text to comply with "final 5-point plan text" schema requirement
    dummy_action = "1. Isolate plants.\n2. Apply fungicide..." 

    session_id = db.create_session(
        user_id=user_id,
        crop_type="Tomato",
        image_path="/static/uploads/test.jpg",
        disease_result=dummy_disease,
        weather_risk=dummy_weather,
        market_rec=json.dumps({"decision": "TREAT"}),
        action_plan=dummy_action
    )
    print(f"[✓] Session logged successfully. (Session ID: {session_id})")

    # 3. Test Agent Logging
    db.log_agent_execution(session_id, "pest", "Image scan", dummy_disease, latency_ms=450)
    db.log_agent_execution(session_id, "weather", "Weather API check", dummy_weather, latency_ms=800)
    print("[✓] Agent execution metrics logged.")

    # 4. Test Updates
    db.update_session_pdf(session_id, "/reports/test.pdf")
    db.update_session_email_status(session_id, 1)
    print("[✓] PDF path and Email status updated.")

    # 5. Test Analytics
    print("\n--- Analytics Readout ---")
    print("Agent Frequency:", db.get_agent_trigger_frequency())
    print("Disease Distribution:", db.get_disease_distribution())
    print("Risk Trend:", db.get_risk_level_trend())
    print("Query Volume:", db.get_query_volume_by_day())
    print("="*60)

if __name__ == "__main__":
    test_database_layer()