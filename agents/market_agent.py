import os
import csv
import time
import json
import logging
import re
from typing import Dict, Any
import chromadb
from chromadb.utils import embedding_functions

from services.groq_client import GroqClient
from utils.json_parser import extract_json_from_text

logger = logging.getLogger(__name__)

# CSV commodity aliases for AI-derived crop names (approved crop workflow):
# the model's "Pepper (Bell)" maps to the Agmarknet commodity "Capsicum".
_COMMODITY_ALIASES = {"pepper (bell)": "capsicum"}

class MarketAgent:
    """
    Agent 5 — Market Price & Economic Advisory Agent
    Computes cost-benefit of treatment vs crop value at current mandi prices.
    Integrates Static CSV data (Agmarknet) + ChromaDB + Groq LLaMA 3.1.
    """
    def __init__(self, mandi_csv_path: str = "knowledge_base/source_docs/mandi_prices.csv"):
        self.groq_client = GroqClient(model="openai/gpt-oss-20b", temperature=0.1) # Low temp for financial math
        self.mandi_csv_path = mandi_csv_path
        
        # Initialize ChromaDB connection for treatment cost context
        kb_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "knowledge_base")
        self.chroma_db_dir = os.path.join(kb_dir, "chroma_db")
        
        try:
            self.db_client = chromadb.PersistentClient(path=self.chroma_db_dir)
            self.emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
            self.collection = self.db_client.get_collection(
                name="icar_guidelines",
                embedding_function=self.emb_fn
            )
            self.db_available = True
        except Exception as e:
            logger.warning(f"ChromaDB not available for Market Agent context: {str(e)}")
            self.db_available = False

    def _get_mandi_price(self, crop_type: str, state_district: str) -> Dict[str, Any]:
        """
        Looks up the current wholesale price from the static Agmarknet CSV.
        Prioritizes: 1. District Match -> 2. State Match -> 3. True National Average.
        """
        crop_type = (crop_type or "").strip().lower()
        if not crop_type:
            # Never fuzzy-match an empty crop against arbitrary rows
            # (would silently return the first matching district's price).
            return {"price_per_quintal": 0, "market": "Crop not specified", "found": False}
        crop_type = _COMMODITY_ALIASES.get(crop_type, crop_type)
        
        # Parse query, e.g. "New Delhi, Delhi" -> ["new", "delhi", "delhi"]
        query_parts = [p.strip().lower() for p in re.split(r'[, \-]+', str(state_district)) if len(p.strip()) > 2]
        
        state_match = None
        all_prices = []

        if not os.path.exists(self.mandi_csv_path):
            logger.warning(f"Mandi CSV not found at {self.mandi_csv_path}. Using fallback estimation.")
            return {"price_per_quintal": 2200, "market": "National Average (Estimated)", "found": False}

        try:
            with open(self.mandi_csv_path, mode='r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    row_crop = row.get("crop", "").lower()
                    
                    # Fuzzy match for crop
                    if crop_type in row_crop or row_crop in crop_type:
                        try:
                            price = float(row.get("price", 0))
                        except ValueError:
                            continue
                            
                        if price <= 0:
                            continue
                            
                        market_name = row.get('market', 'Unknown')
                        state_name = row.get('state', 'Unknown')
                        district_name = row.get('district', 'Unknown')
                        full_market_str = f"{market_name}, {state_name}"
                        
                        all_prices.append(price)
                        
                        row_state_clean = state_name.lower()
                        row_district_clean = district_name.lower()
                        
                        # 1. Prioritize District Match
                        # If any significant word from user query matches the CSV district, return immediately.
                        if any(part in row_district_clean or row_district_clean in part for part in query_parts):
                            return {
                                "price_per_quintal": price,
                                "market": full_market_str,
                                "found": True
                            }
                        
                        # 2. Secondary Priority: State Match
                        # Save it, but keep looking in case a perfect District match appears later.
                        if not state_match:
                            if any(part in row_state_clean or row_state_clean in part for part in query_parts):
                                state_match = {
                                    "price_per_quintal": price,
                                    "market": f"{full_market_str} (State Fallback)",
                                    "found": True
                                }

            # 3. If loop finishes with no district match, return the saved state match
            if state_match:
                return state_match
                
            # 4. If neither district nor state matched, compute a True National Average
            if all_prices:
                avg_price = round(sum(all_prices) / len(all_prices), 2)
                return {
                    "price_per_quintal": avg_price, 
                    "market": "National Average (Fallback)", 
                    "found": False
                }
                
        except Exception as e:
            logger.error(f"Error reading Mandi CSV: {str(e)}")

        return {"price_per_quintal": 2200, "market": "National Average (Fallback)", "found": False}

    def _retrieve_treatment_context(self, disease_class: str) -> str:
        """Queries ChromaDB to find the specific chemicals used for the disease."""
        if not self.db_available:
            return "Standard broad-spectrum fungicide/pesticide."
            
        try:
            results = self.collection.query(
                query_texts=[f"Chemical treatment and pesticide cost for {disease_class}"],
                n_results=1
            )
            if results and "documents" in results and results["documents"] and results["documents"][0]:
                return results["documents"][0][0]
            return "Standard chemical treatment."
        except Exception as e:
            logger.warning(f"ChromaDB query failed: {str(e)}")
            return "Standard chemical treatment."

    def process(self, crop_type: str, disease_class: str, state_district: str) -> Dict[str, Any]:
        """Executes the Economic Advisory Pipeline."""
        start_time = time.time()
        
        # 1. Gather Data
        mandi_data = self._get_mandi_price(crop_type, state_district)
        treatment_context = self._retrieve_treatment_context(disease_class)
        
        # 2. Economic Reasoning via Groq LLaMA 3.1
        system_prompt = "You are an expert agricultural economist. Perform a cost-benefit analysis for crop disease treatment. Calculate Return on Investment (ROI). Respond ONLY with valid JSON."
        
        user_prompt = f"""
        Perform an economic analysis for treating a crop disease.

        Crop: {crop_type}
        Disease Detected: {disease_class}
        Location: {state_district}
        Current Mandi Price: ₹{mandi_data['price_per_quintal']} / quintal (Market: {mandi_data['market']})
        Treatment Context (Chemicals): {treatment_context}
        
        Task:
        1. Estimate the percentage yield loss if the disease is left untreated.
        2. Estimate the total cost of treatment per acre (chemicals + labor) in INR (₹).
        3. Calculate the economic decision (TREAT or DO NOT TREAT).
        4. Estimate the ROI multiplier (Value of crop saved / Cost of treatment).
        
        Make reasonable agronomical estimates for yield/acre based on the crop type.

        Respond EXACTLY with this JSON schema:
        {{
            "mandi_price_current": "₹<price> / quintal (<market>)",
            "estimated_yield_loss_untreated": "<percentage range, e.g., 35-50%>",
            "treatment_cost_per_acre": "₹<cost>",
            "roi_multiplier": <float, e.g., 4.6>,
            "economic_decision": "<TREAT | DO NOT TREAT> — <Brief 1-sentence justification>"
        }}
        """
        
        try:
            raw_response = self.groq_client.generate_json(system_prompt, user_prompt)
            clean_json_str = extract_json_from_text(raw_response)
            economic_data = json.loads(clean_json_str)
            
            economic_data["raw_mandi_data"] = mandi_data
            economic_data["latency_ms"] = int((time.time() - start_time) * 1000)
            
            return economic_data
            
        except Exception as e:
            logger.error(f"Market economic synthesis failed: {str(e)}")
            return {
                "mandi_price_current": f"₹{mandi_data['price_per_quintal']} / quintal ({mandi_data['market']})",
                "estimated_yield_loss_untreated": "Unknown",
                "treatment_cost_per_acre": "Unknown",
                "roi_multiplier": 0.0,
                "economic_decision": "Consult local agronomist for cost-benefit analysis.",
                "error": str(e),
                "latency_ms": int((time.time() - start_time) * 1000)
            }