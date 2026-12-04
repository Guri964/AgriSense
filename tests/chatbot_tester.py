import os
import sys
from dotenv import load_dotenv

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Load .env from project root
load_dotenv()

from services.chatbot_service import ChatbotService
def test_chatbot():
    print("="*60)
    print(" AgriSense Chatbot Tester ")
    print("="*60)

    if not os.getenv("GROQ_API_KEY"):
        print("\n[-] ERROR: GROQ_API_KEY missing in .env")
        return

    chatbot = ChatbotService()
    
    # Mock Orchestrator Output to act as our session context
    mock_context = {
        "detected_disease": "Wheat___Yellow_Rust",
        "confidence_score": 0.96,
        "weather_risk_score": 9,
        "economic_decision": "TREAT IMMEDIATELY",
        "clinical_advisory_paragraph": "Given the detection of Yellow Rust alongside high humidity, the disease will spread rapidly. Economic analysis strongly favors chemical intervention.",
        "final_farmer_action_plan": [
            "1. Apply Propiconazole 25 EC",
            "2. Ensure field drainage."
        ]
    }
    
    history = []

    print("\n[+] Context Loaded: Wheat Yellow Rust, Critical Weather Risk")
    print("[+] Type 'exit' to quit.\n")

    while True:
        try:
            user_input = input("Farmer: ")
            if user_input.lower() in ['exit', 'quit']:
                break
                
            print("AgriSense AI: [Thinking...]")
            
            # Generate Reply
            reply = chatbot.generate_reply(user_input, mock_context, history)
            
            print(f"AgriSense AI: {reply}\n")
            
            # Update local history for next iteration
            history.append({"role": "user", "content": user_input})
            history.append({"role": "assistant", "content": reply})
            
            # Keep only last 10 messages (5 turns)
            history = history[-10:]
            
        except KeyboardInterrupt:
            break

if __name__ == "__main__":
    test_chatbot()