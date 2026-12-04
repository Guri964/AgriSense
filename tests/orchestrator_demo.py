import time
import json
import os
import sys

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.orchestrator_agent import OrchestratorAgent

# -------------------------------------------------------------------
# Mock Agents to simulate the pipeline without needing ML models/CSV
# -------------------------------------------------------------------
class MockPestAgent:
    def process(self, image_path):
        time.sleep(0.5) # Simulate CNN inference
        return {"disease_class": "Wheat___Yellow_Rust", "confidence_score": 0.94, "latency_ms": 500}

class MockRagAgent:
    def process(self, crop, disease):
        time.sleep(1.2) # Simulate ChromaDB + LLM
        return {
            "advisory_points": ["Apply Propiconazole 25 EC", "Ensure field drainage"],
            "retrieved_chunks_count": 3,
            "latency_ms": 1200
        }

class MockWeatherAgent:
    def process(self, lat, lon, disease):
        time.sleep(0.8) # Simulate API call
        return {
            "weather_risk_score": 8,
            "risk_modifier": "Upgrade",
            "climate_advisory": "High humidity (85%) and 20°C temps are rapidly accelerating Rust spread.",
            "latency_ms": 800
        }

class MockMarketAgent:
    def process(self, crop, disease, location):
        time.sleep(1.0) # Simulate CSV lookup + LLM
        return {
            "economic_decision": "TREAT",
            "roi_multiplier": 5.2,
            "mandi_price_current": "₹2200 / quintal",
            "latency_ms": 1000
        }

def run_demo():
    print("="*60)
    print(" AgriSense Orchestrator - Full Pipeline Simulation ")
    print("="*60)
    
    if not os.getenv("GROQ_API_KEY"):
        print("\n[!] WARNING: GROQ_API_KEY is not set.")
        print("    The final synthesis step requires the Groq API.")
        print("    Set it via: export GROQ_API_KEY='your_key'\n")

    # Instantiate Orchestrator with mock workers
    orchestrator = OrchestratorAgent(
        pest_agent=MockPestAgent(),
        rag_agent=MockRagAgent(),
        weather_agent=MockWeatherAgent(),
        market_agent=MockMarketAgent()
    )

    query = "My wheat crop is developing yellow powdery spots on the leaves. What should I do?"
    crop = "Wheat"
    location = "Ludhiana, Punjab"
    active_agents = ["pest", "rag", "weather", "market"] # Simulating Agent 1 Intent Output

    print(f"[+] Farmer Query: '{query}'")
    print(f"[+] Initiating Fan-Out/Fan-In Architecture...")
    
    start = time.time()
    
    # Execute Pipeline
    result = orchestrator.process(
        query=query,
        image_path="simulated_upload.jpg",
        crop=crop,
        lat=30.9009,
        lon=75.8572,
        location=location,
        active_agents=active_agents
    )
    
    print(f"[✓] Orchestration Complete in {time.time() - start:.2f} seconds!\n")
    print("="*60)
    print("FINAL JSON OUTPUT (Sent to Frontend/Dashboard)")
    print("="*60)
    print(json.dumps(result, indent=4))

if __name__ == "__main__":
    run_demo()