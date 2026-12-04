import unittest
from unittest.mock import patch, MagicMock
import json
from agents.weather_agent import WeatherAgent

class TestWeatherAgent(unittest.TestCase):

    def setUp(self):
        # Prevent actual API calls during initialization if necessary
        with patch('os.getenv', return_value="mock_api_key"):
            self.agent = WeatherAgent()

    @patch.object(WeatherAgent, '_fetch_meteorological_data')
    @patch('services.groq_client.GroqClient.generate_json')
    def test_fungal_risk_upgrade(self, mock_generate_json, mock_fetch_weather):
        # Simulate Fungal High-Risk Conditions: Hum > 80%, Temp 15-22C, Rain
        mock_fetch_weather.return_value = {
            "current_temperature_c": 18,
            "current_humidity_pct": 85,
            "wind_speed_ms": 2.1,
            "rainfall_1h_mm": 5.0,
            "uv_index": 2,
            "weather_condition": "Rain",
            "forecast_48h_heavy_rain": False,
            "forecast_48h_frost": False
        }
        
        mock_generate_json.return_value = json.dumps({
            "weather_risk_score": 8,
            "risk_modifier": "Upgrade",
            "climate_advisory": "High humidity and cool temperatures are highly favorable for fungal spread."
        })

        result = self.agent.process(28.6139, 77.2090, "Wheat___Yellow_Rust")
        
        self.assertEqual(result["risk_modifier"], "Upgrade")
        self.assertEqual(result["weather_risk_score"], 8)
        self.assertIn("raw_weather_data", result)

    @patch.object(WeatherAgent, '_fetch_meteorological_data')
    @patch('services.groq_client.GroqClient.generate_json')
    def test_bacterial_risk_upgrade(self, mock_generate_json, mock_fetch_weather):
        # Simulate Bacterial High-Risk Conditions: Hum High, Temp 25-30C, Low Wind
        mock_fetch_weather.return_value = {
            "current_temperature_c": 28,
            "current_humidity_pct": 88,
            "wind_speed_ms": 0.5,
            "rainfall_1h_mm": 0,
            "uv_index": 5,
            "weather_condition": "Clouds",
            "forecast_48h_heavy_rain": False,
            "forecast_48h_frost": False
        }
        
        mock_generate_json.return_value = json.dumps({
            "weather_risk_score": 7,
            "risk_modifier": "Upgrade",
            "climate_advisory": "Warm and humid conditions with low wind accelerate bacterial growth."
        })

        result = self.agent.process(28.6139, 77.2090, "Tomato___Bacterial_spot")
        self.assertEqual(result["risk_modifier"], "Upgrade")

    @patch.object(WeatherAgent, '_fetch_meteorological_data')
    @patch('services.groq_client.GroqClient.generate_json')
    def test_viral_pest_risk_upgrade(self, mock_generate_json, mock_fetch_weather):
        # Simulate Viral/Pest High-Risk Conditions: Dry, Temp >35C, Low Hum
        mock_fetch_weather.return_value = {
            "current_temperature_c": 38,
            "current_humidity_pct": 20,
            "wind_speed_ms": 3.0,
            "rainfall_1h_mm": 0,
            "uv_index": 10,
            "weather_condition": "Clear",
            "forecast_48h_heavy_rain": False,
            "forecast_48h_frost": False
        }
        
        mock_generate_json.return_value = json.dumps({
            "weather_risk_score": 9,
            "risk_modifier": "Upgrade",
            "climate_advisory": "Hot, dry conditions highly accelerate pest reproduction and viral transmission."
        })

        result = self.agent.process(28.6139, 77.2090, "Corn___Aphids")
        self.assertEqual(result["risk_modifier"], "Upgrade")

    @patch.object(WeatherAgent, '_fetch_meteorological_data')
    @patch('services.groq_client.GroqClient.generate_json')
    def test_forecast_delay_treatment(self, mock_generate_json, mock_fetch_weather):
        # Simulate upcoming heavy rain/frost to delay treatment
        mock_fetch_weather.return_value = {
            "current_temperature_c": 20,
            "current_humidity_pct": 50,
            "wind_speed_ms": 2.0,
            "rainfall_1h_mm": 0,
            "uv_index": 4,
            "weather_condition": "Clear",
            "forecast_48h_heavy_rain": True,
            "forecast_48h_frost": False
        }
        
        mock_generate_json.return_value = json.dumps({
            "weather_risk_score": 4,
            "risk_modifier": "Delay Treatment",
            "climate_advisory": "Heavy rain forecast within 48 hours; delay pesticide application to prevent wash-off."
        })

        result = self.agent.process(28.6139, 77.2090, "Potato___Early_blight")
        self.assertEqual(result["risk_modifier"], "Delay Treatment")

if __name__ == '__main__':
    unittest.main()