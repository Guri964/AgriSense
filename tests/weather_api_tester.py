import argparse
import json
import sys
import os

# Add parent directory to path so we can import 'agents'
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.weather_agent import WeatherAgent

def test_weather_api(lat: float, lon: float, disease: str):
    """
    Standalone script to test the Weather Agent end-to-end.
    Requires OPENWEATHER_API_KEY and GROQ_API_KEY in the environment.
    """
    print(f"\n[+] Initializing Weather Agent...")
    print(f"    Target Coordinates: Latitude {lat}, Longitude {lon}")
    print(f"    Detected Disease: {disease}")
    
    agent = WeatherAgent()
    
    if not agent.weather_api_key or not agent.groq_client.api_key:
        print("[-] WARNING: Missing API keys in environment. Analysis will fail or return fallbacks.")
        
    print("\n[+] Executing risk analysis (Fetching weather + Groq LLM synthesis)...")
    
    try:
        result = agent.process(lat, lon, disease)
        
        print("\n[+] Execution Complete! Final Output JSON:")
        print("-" * 50)
        print(json.dumps(result, indent=4))
        print("-" * 50)
        
        if "error" in result:
            print("\n[!] Finished with errors.")
        else:
            print(f"\n[✓] Success in {result.get('latency_ms', 0)}ms")
            
    except Exception as e:
        print(f"\n[-] Critical Failure: {str(e)}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test the AgriSense Weather Agent.")
    parser.add_argument("--lat", type=float, default=28.6139, help="Latitude (Default: 28.6139 - New Delhi)")
    parser.add_argument("--lon", type=float, default=77.2090, help="Longitude (Default: 77.2090 - New Delhi)")
    parser.add_argument("--disease", type=str, default="Wheat___Yellow_Rust", help="Disease Class Name")
    
    args = parser.parse_args()
    test_weather_api(args.lat, args.lon, args.disease)