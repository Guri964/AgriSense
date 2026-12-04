import argparse
import json
import sys
import os
import csv
from dotenv import load_dotenv
load_dotenv()
# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.market_agent import MarketAgent

def generate_mock_agmarknet_csv(file_path: str):
    """Creates a realistic mock Mandi price CSV for testing purposes."""
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    if not os.path.exists(file_path):
        print(f"[*] Generating realistic mock Agmarknet CSV at {file_path}")
        with open(file_path, mode='w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(["state", "district", "market", "crop", "price"])
            # Haryana / Rewari Entries
            writer.writerow(["Haryana", "Rewari", "Rewari Mandi", "tomato", "1950"])
            writer.writerow(["Haryana", "Rewari", "Rewari Mandi", "potato", "1250"])
            writer.writerow(["Haryana", "Rewari", "Rewari Mandi", "pepper", "3400"])
            # Other States
            writer.writerow(["Uttar Pradesh", "Agra", "Agra APMC", "potato", "1100"])
            writer.writerow(["Uttar Pradesh", "Lucknow", "Lucknow Mandi", "wheat", "2180"])
            writer.writerow(["Maharashtra", "Nashik", "Lasalgaon", "tomato", "1800"])
            writer.writerow(["Karnataka", "Bangalore", "Kolar", "tomato", "2100"])
            writer.writerow(["Maharashtra", "Pune", "Pune APMC", "pepper", "3500"])
            writer.writerow(["Haryana", "Karnal", "Karnal Mandi", "rice", "3200"])

def test_market_api(crop: str, disease: str, location: str):
    """Standalone script to test the Market Agent."""
    
    csv_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "knowledge_base", "source_docs", "mandi_prices.csv")
    generate_mock_agmarknet_csv(csv_path)

    print(f"\n[+] Initializing Market & Economic Agent...")
    print(f"    Crop: {crop}")
    print(f"    Disease: {disease}")
    print(f"    Location: {location}")
    
    agent = MarketAgent(mandi_csv_path=csv_path)
    
    if not getattr(agent, 'groq_client', None) or not getattr(agent.groq_client, 'api_key', None):
        print("[-] WARNING: Missing GROQ_API_KEY in environment.")
        
    print("\n[+] Executing Economic Risk Analysis...")
    
    try:
        result = agent.process(crop, disease, location)
        
        print("\n[+] Execution Complete! Final Output JSON:")
        print("-" * 60)
        print(json.dumps(result, indent=4))
        print("-" * 60)
        
        if "error" in result:
            print("\n[!] Finished with errors.")
        else:
            print(f"\n[✓] Success in {result.get('latency_ms', 0)}ms")
            
    except Exception as e:
        print(f"\n[-] Critical Failure: {str(e)}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test the AgriSense Market Agent.")
    parser.add_argument("--crop", type=str, default="Tomato", help="Crop name")
    parser.add_argument("--disease", type=str, default="Tomato_Late_blight", help="Disease name")
    parser.add_argument("--location", type=str, default="Rewari, Haryana", help="Farmer Location")
    
    args = parser.parse_args()
    test_market_api(args.crop, args.disease, args.location)