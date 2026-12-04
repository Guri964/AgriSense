import os
import time
import json
import logging
import requests
from typing import Dict, Any

from services.groq_client import GroqClient
from utils.json_parser import extract_json_from_text

logger = logging.getLogger(__name__)

class WeatherAgent:
    """
    Agent 4 — Weather & Climate Risk Assessment Agent
    Fetches real-time meteorological data and performs LLM-based risk analysis 
    to determine disease acceleration/mitigation.
    """
    def __init__(self):
        self.weather_api_key = os.getenv("OPENWEATHER_API_KEY")
        self.groq_client = GroqClient(model="openai/gpt-oss-20b", temperature=0.1) # Low temp for strict rule adherence
        
        if not self.weather_api_key:
            logger.warning("OPENWEATHER_API_KEY is missing. Weather Agent will use fallback data.")

    def _fetch_meteorological_data(self, lat: float, lon: float) -> Dict[str, Any]:
        """
        Fetches current weather, UV index, and 48-hour forecast data from OpenWeatherMap.
        """
        if not self.weather_api_key:
            return {"error": "API Key Missing"}

        try:
            # Fetch current weather
            current_url = f"https://api.openweathermap.org/data/2.5/weather?lat={lat}&lon={lon}&appid={self.weather_api_key}&units=metric"
            current_res = requests.get(current_url, timeout=5)
            current_res.raise_for_status()
            current_data = current_res.json()

            # Fetch forecast (for 48hr frost/rain check)
            forecast_url = f"https://api.openweathermap.org/data/2.5/forecast?lat={lat}&lon={lon}&appid={self.weather_api_key}&units=metric"
            forecast_res = requests.get(forecast_url, timeout=5)
            forecast_res.raise_for_status()
            forecast_data = forecast_res.json()

            # Fetch UV Index (Standard Free API endpoint)
            uv_url = f"https://api.openweathermap.org/data/2.5/uvi?lat={lat}&lon={lon}&appid={self.weather_api_key}"
            uv_res = requests.get(uv_url, timeout=5)
            uv_value = uv_res.json().get("value", 0) if uv_res.status_code == 200 else 0

            # Extract next 48 hours (approx 16 3-hour intervals)
            upcoming_forecasts = forecast_data.get("list", [])[:16]
            heavy_rain_forecast = any(f.get("rain", {}).get("3h", 0) > 10 for f in upcoming_forecasts)
            frost_forecast = any(f.get("main", {}).get("temp_min", 10) < 2 for f in upcoming_forecasts)

            return {
                "current_temperature_c": current_data.get("main", {}).get("temp"),
                "current_humidity_pct": current_data.get("main", {}).get("humidity"),
                "wind_speed_ms": current_data.get("wind", {}).get("speed"),
                "rainfall_1h_mm": current_data.get("rain", {}).get("1h", 0),
                "uv_index": uv_value,
                "weather_condition": current_data.get("weather", [{}])[0].get("main"),
                "forecast_48h_heavy_rain": heavy_rain_forecast,
                "forecast_48h_frost": frost_forecast
            }

        except requests.exceptions.RequestException as e:
            logger.error(f"OpenWeatherMap API error: {str(e)}")
            return {"error": f"API request failed: {str(e)}"}

    def process(self, lat: float, lon: float, disease_class: str) -> Dict[str, Any]:
        """
        Executes the Weather Risk Analysis pipeline.
        Applies Disease-Weather Correlation Logic via Groq.
        """
        start_time = time.time()
        
        # Default fallback values (New Delhi)
        lat = lat if lat else 28.6139  
        lon = lon if lon else 77.2090  
        disease_class = disease_class if disease_class else "Unknown Disease"

        # 1. Fetch Weather Data
        weather_data = self._fetch_meteorological_data(lat, lon)
        
        if "error" in weather_data:
            logger.warning("Weather API failed, returning neutral risk.")
            return {
                "weather_risk_score": 5,
                "risk_modifier": "Neutral",
                "climate_advisory": "Weather data currently unavailable. Standard disease progression expected.",
                "latency_ms": int((time.time() - start_time) * 1000)
            }

        # 2. Risk Escalation Synthesis via Groq
        system_prompt = "You are an expert agricultural climate risk analyst. Apply strict environmental rules to determine disease risk modifiers. Respond ONLY with valid JSON."
        
        user_prompt = f"""
        Analyze whether current weather conditions are worsening the crop disease risk.
        
        Detected Disease: {disease_class}
        Current Weather Metrics: {json.dumps(weather_data, indent=2)}
        
        Apply the following Risk Logic STRICTLY:
        1. Fungal (e.g., Rust, Blight): IF Humidity > 80% AND Temp 15-22°C AND Recent rain THEN "risk_modifier" = "Upgrade"
        2. Bacterial: IF High humidity AND Warm temp (25-30°C) AND Low wind THEN "risk_modifier" = "Upgrade"
        3. Viral / Pest (e.g., Aphids): IF Dry AND Hot (>35°C) AND Low humidity THEN "risk_modifier" = "Upgrade"
        4. Any Disease: IF forecast_48h_frost is true OR forecast_48h_heavy_rain is true THEN "risk_modifier" = "Delay Treatment"
        5. If none of the above apply, "risk_modifier" = "Neutral"

        Respond EXACTLY with this JSON schema:
        {{
            "weather_risk_score": <int 1-10, where 10 is most critical>,
            "risk_modifier": "<Upgrade | Downgrade | Neutral | Delay Treatment>",
            "climate_advisory": "<1 sentence urgent climate advisory for farmer explaining the risk>"
        }}
        """
        
        try:
            raw_response = self.groq_client.generate_json(system_prompt, user_prompt)
            clean_json_str = extract_json_from_text(raw_response)
            risk_data = json.loads(clean_json_str)
            
            # Append metadata
            risk_data["raw_weather_data"] = weather_data
            risk_data["latency_ms"] = int((time.time() - start_time) * 1000)
            
            return risk_data
            
        except Exception as e:
            logger.error(f"Weather risk synthesis failed: {str(e)}")
            return {
                "weather_risk_score": 5,
                "risk_modifier": "Neutral",
                "climate_advisory": "Could not compute precise weather risk. Monitor crops closely.",
                "raw_weather_data": weather_data,
                "error": str(e),
                "latency_ms": int((time.time() - start_time) * 1000)
            }