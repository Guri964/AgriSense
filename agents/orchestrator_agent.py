import os
import json
import time
import logging
import concurrent.futures
from typing import Dict, Any, List

from services.groq_client import GroqClient
from services.database_service import DatabaseService
from utils.json_parser import extract_json_from_text

logger = logging.getLogger(__name__)

# Overall risk ladder used by _calculate_overall_risk / _apply_weather_modifier
RISK_LEVEL_ORDER = ["Low", "Moderate", "High", "Critical"]

class OrchestratorAgent:
    """
    Agent 6 — Central Orchestrator & Synthesis Agent
    Executes the multi-agent graph, synthesizes outputs, and logs everything to SQLite.
    """
    def __init__(self, pest_agent=None, rag_agent=None, weather_agent=None, market_agent=None):
        self.groq_client = GroqClient(model="openai/gpt-oss-20b", temperature=0.2)
        self.db_service = DatabaseService()
        
        self.agents = {
            "pest": pest_agent,
            "rag": rag_agent,
            "weather": weather_agent,
            "market": market_agent
        }
        self.timeout_seconds = 45

    def _calculate_overall_risk(self, disease_class: str, confidence: float) -> str:
        if not disease_class or "healthy" in disease_class.lower():
            return "Low"
        if confidence >= 0.85:
            return "Critical"
        elif confidence >= 0.65:
            return "High"
        elif confidence >= 0.45:
            return "Moderate"
        return "Low"

    def _resolve_crop(self, farmer_crop, detected_crop, crop_supported):
        """Resolve the final crop and how it was obtained (approved AI-detected
        crop workflow). Returns (resolved_crop, crop_source, crop_required)."""
        farmer = (farmer_crop or "").strip()
        # "Unknown" was the old required-field sentinel — treat it as blank.
        if farmer.lower() == "unknown":
            farmer = ""
        if detected_crop and crop_supported:
            if farmer and farmer.lower() != detected_crop.lower():
                # The farmer explicitly corrected the AI detection.
                return farmer, "farmer_corrected", False
            return detected_crop, "ai_detected", False
        if farmer:
            return farmer, "farmer_provided", False
        # Neither the AI nor the farmer supplied a crop -> ask for manual entry.
        return "", None, True

    def _apply_weather_modifier(self, risk_level: str, modifier: str) -> str:
        """Escalate/demote the CNN-derived overall risk with the Weather agent's
        verdict (approved fix item 9): one step per direction, bounded by the ladder.
        This also drives the email alert, which only fires on Critical/High."""
        if not isinstance(modifier, str):
            return risk_level
        direction = modifier.strip().lower()
        if direction not in ("upgrade", "downgrade"):
            return risk_level
        try:
            index = RISK_LEVEL_ORDER.index(risk_level)
        except ValueError:
            return risk_level
        delta = 1 if direction == "upgrade" else -1
        new_level = RISK_LEVEL_ORDER[
            max(0, min(len(RISK_LEVEL_ORDER) - 1, index + delta))
        ]
        if new_level != risk_level:
            logger.info(
                f"Weather modifier {modifier!r} adjusted overall risk: "
                f"{risk_level} -> {new_level}"
            )
        return new_level

    def _execute_agent_safe(self, agent_name: str, agent_instance, method_name: str, *args) -> Dict[str, Any]:
        start_time = time.time()
        try:
            func = getattr(agent_instance, method_name)
            result = func(*args)
            return result
        except Exception as e:
            logger.error(f"{agent_name.upper()} Agent Failed: {str(e)}", exc_info=True)
            return {"error": str(e), "latency_ms": int((time.time() - start_time) * 1000)}

    def process(
    self,
    query: str,
    image_path: str,
    crop: str,
    lat: float,
    lon: float,
    location: str,
    active_agents: List[str],
    user_email: str = "",
    user_id: int = 0
) -> Dict[str, Any]:
        workflow_start = time.time()
        shared_results = {"detection": {}, "rag": {}, "weather": {}, "market": {}}
        agent_latencies = {}

        force_full_diagnostic = bool(image_path)
        active_agents_str = " ".join([str(a).lower() for a in active_agents])
        
        has_rag = True if force_full_diagnostic else "rag" in active_agents_str
        has_weather = True if force_full_diagnostic else ("weather" in active_agents_str or "climate" in active_agents_str)
        has_market = True if force_full_diagnostic else ("market" in active_agents_str or "economic" in active_agents_str)

        disease_class = "Unknown_Disease"
        confidence = 0.0
        detected_crop = None
        crop_supported = False
        
        if self.agents.get("pest") and image_path:
            try:
                pest_res = self.agents["pest"].process(image_path)
                disease_class = pest_res.get("disease_class", "Unknown_Disease")
                confidence = float(pest_res.get("confidence_score", 0.0))
                detected_crop = pest_res.get("crop_detected")
                crop_supported = bool(pest_res.get("crop_supported", False))
                shared_results["detection"] = pest_res
                agent_latencies["pest_agent"] = pest_res.get("latency_ms", 0)
            except Exception as e:
                logger.error(f"PestDetection failed: {e}")

        # AI-detected crop workflow: resolve the crop BEFORE Market/RAG run so
        # every downstream agent sees the same value.
        resolved_crop, crop_source, crop_required = self._resolve_crop(
            crop, detected_crop, crop_supported
        )

        overall_risk_level = self._calculate_overall_risk(disease_class, confidence)

        futures_map = {}
        executor = concurrent.futures.ThreadPoolExecutor(max_workers=3)
        
        try:
            if has_weather and self.agents.get("weather"):
                futures_map["weather"] = executor.submit(self._execute_agent_safe, "WEATHER", self.agents["weather"], "process", lat, lon, disease_class)
            if has_market and self.agents.get("market"):
                futures_map["market"] = executor.submit(self._execute_agent_safe, "MARKET", self.agents["market"], "process", resolved_crop, disease_class, location)
            if has_rag and self.agents.get("rag"):
                futures_map["rag"] = executor.submit(self._execute_agent_safe, "RAG", self.agents["rag"], "process", resolved_crop, disease_class)

            for agent_key, future in futures_map.items():
                try:
                    result = future.result(timeout=self.timeout_seconds)
                    shared_results[agent_key] = result
                    agent_latencies[f"{agent_key}_agent"] = result.get("latency_ms", 0)
                except concurrent.futures.TimeoutError:
                    shared_results[agent_key] = {"error": "Timeout Error"}
                except Exception as e:
                    shared_results[agent_key] = {"error": "Resolution Error"}
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

        # The Weather verdict must influence the overall risk (approved fix item 9):
        # e.g. a Moderate detection under highly conducive conditions escalates to
        # High, which also gates the email alert. Healthy crops are exempt.
        weather_result = shared_results.get("weather") or {}
        weather_modifier = (
            weather_result.get("risk_modifier", "") if isinstance(weather_result, dict) else ""
        )
        if "healthy" not in disease_class.lower():
            overall_risk_level = self._apply_weather_modifier(overall_risk_level, weather_modifier)

        final_plan = self._synthesize_final_plan(query, disease_class, confidence, overall_risk_level, shared_results)
        
        final_plan["crop"] = resolved_crop
        final_plan["crop_detected"] = detected_crop
        final_plan["crop_source"] = crop_source
        final_plan["crop_required"] = crop_required
        final_plan["location"] = location
        final_plan["agent_latencies"] = agent_latencies
        final_plan["total_latency_ms"] = int((time.time() - workflow_start) * 1000)
        final_plan["raw_agent_outputs"] = shared_results

        if not user_id and user_email:
            try:
                user = self.db_service.get_user_by_email(user_email)
                if user:
                    user_id = user["id"]
            except Exception as e:
                logger.error(f"user_id fallback lookup failed: {e}")

        
        db_session_id = None
        try:
            db_session_id = self.db_service.create_session(
                user_id=user_id,
                crop_type=resolved_crop,
                image_path=image_path,
                disease_result=json.dumps(shared_results.get("detection", {})),
                weather_risk=json.dumps(shared_results.get("weather", {})),
                market_rec=json.dumps(shared_results.get("market", {})),
                action_plan=json.dumps(final_plan)
            )
            
            for agent_name, res in shared_results.items():
                if res and not "error" in res:
                    self.db_service.log_agent_execution(
                        db_session_id, agent_name, f"Processed {resolved_crop or 'crop unresolved'}", json.dumps(res), agent_latencies.get(f"{agent_name}_agent", 0)
                    )
        except Exception as e:
            logger.error(f"Database persistence failed: {e}")

        if db_session_id:
            # PDF
            try:
                from services.pdf_service import generate_report
                pdf_result = generate_report(str(db_session_id), final_plan)
                if pdf_result and pdf_result.get("pdf_path"):
                    final_plan["pdf_report_path"] = pdf_result["pdf_path"]
                    final_plan["pdf_report_url"] = pdf_result.get("download_url", "")
                    self.db_service.update_session_pdf(db_session_id, pdf_result["pdf_path"])
            except Exception as e:
                logger.error(f"PDF Generation Failed: {e}")

            # Email
            logger.info("EMAIL FLOW STARTED")
            logger.info(f"EMAIL TARGET: {repr(user_email)}")
            logger.info(f"EMAIL SESSION ID: {db_session_id}")
            logger.info(f"EMAIL RISK LEVEL: {overall_risk_level}")

            if overall_risk_level in ["Critical", "High"] and user_email:
                try:
                    from services.email_service import EmailService
                    email_service = EmailService()
                    if email_service.send_alert(user_email, final_plan, str(db_session_id)):
                        self.db_service.update_session_email_status(db_session_id, 1)
                        logger.info("EMAIL SENT SUCCESSFULLY")
                    else:
                        logger.warning("EMAIL FLOW: send_alert returned False — check SMTP config")
                except Exception as e:
                    logger.error(f"EMAIL FAILED: {e}", exc_info=True)
            else:
                logger.warning(
                    f"EMAIL SKIPPED — risk_level={overall_risk_level!r}, "
                    f"user_email_present={bool(user_email)}"
                )

        return final_plan

    def _synthesize_final_plan(self, query: str, disease: str, confidence: float, risk_level: str, shared_results: Dict[str, Any]) -> Dict[str, Any]:
        system_prompt = "You are the AgriSense Chief Agronomist. Synthesize data from specialized agents into a unified, actionable JSON response. Never use markdown formatting in your response. Ensure the exact JSON schema is followed."
        
        rag_data = shared_results.get("rag", {})
        weather_data = shared_results.get("weather", {})
        market_data = shared_results.get("market", {})

        lightweight_context = {
            "overall_risk_level": risk_level,
            "rag_advisory": rag_data.get("advisory_points", ["Standard treatment advised."]),
            "weather_warning": weather_data.get("climate_advisory", "Weather data currently unavailable."),
            "weather_risk_score": weather_data.get("weather_risk_score", 0),
            "weather_modifier": weather_data.get("risk_modifier", "Neutral"),
            "economic_decision": market_data.get("economic_decision", "Consult Local Expert"),
            "roi_multiplier": market_data.get("roi_multiplier", 1.0)
        }
        
        user_prompt = f"""
        Farmer Query: "{query}"
        Disease Detected: {disease} (Confidence: {confidence})
        
        Essential Agent Data:
        {json.dumps(lightweight_context, indent=2)}
        
        Task: 
        Analyze the detection, RAG treatment, weather risks, and economic data.
        Create a practical, unified 5-point action plan for the farmer.
        Also, generate a professional 3-4 sentence clinical agronomic summary.
        
        Respond EXACTLY with this JSON schema:
        {{
            "overall_risk_level": "{risk_level}",
            "detected_disease": "{disease}",
            "confidence_score": {confidence},
            "weather_risk_score": {lightweight_context['weather_risk_score']},
            "weather_modifier": "{lightweight_context['weather_modifier']}",
            "economic_decision": "{lightweight_context['economic_decision']}",
            "roi_multiplier": {lightweight_context['roi_multiplier']},
            "treatment_advisory": ["<organic point>", "<chemical point>"],
            "climate_advisory": "{lightweight_context['weather_warning']}",
            "final_farmer_action_plan": [
                "1. Immediate action step...",
                "2. Chemical/Organic treatment step...",
                "3. Weather-based precaution...",
                "4. Economic/Market advice...",
                "5. Long-term monitoring/preventative step..."
            ],
            "clinical_advisory_paragraph": "<generate a professional, clinical 3-4 sentence agronomic summary combining the detection, environmental risk, and economic factors>"
        }}
        """
        
        try:
            # 3000 token budget: gpt-oss reasoning tokens are drawn from the same
            # budget, and at 1000 the JSON answer was truncated before Groq's
            # validator saw it (HTTP 400 json_validate_failed — approved fix item 2).
            raw_response = self.groq_client.generate_json(system_prompt, user_prompt, max_tokens=3000)
            clean_json_str = extract_json_from_text(raw_response)
            return json.loads(clean_json_str)
        except Exception as e:
            logger.error(f"Orchestrator Groq synthesis failed: {str(e)}")
            return self._generate_fallback_plan(disease, confidence, risk_level)

    def _generate_fallback_plan(self, disease: str, confidence: float, risk_level: str) -> Dict[str, Any]:
        return {
            "overall_risk_level": risk_level,
            "detected_disease": disease,
            "confidence_score": confidence,
            "weather_risk_score": 0,
            "weather_modifier": "Unknown",
            "economic_decision": "Hold - Consult Expert",
            "roi_multiplier": 1.0,
            "treatment_advisory": ["Apply standard fungicide/pesticide.", "Monitor crop daily."],
            "climate_advisory": "Weather analysis unavailable due to system latency.",
            "final_farmer_action_plan": [
                "1. Quarantine affected crops immediately.",
                "2. Consult local agricultural extension for definitive treatment.",
                "3. Monitor local weather for rain which may wash away chemical applications.",
                "4. Review local market prices before deciding on expensive treatments.",
                "5. Resubmit image to AgriSense later for updated analysis."
            ],
            "clinical_advisory_paragraph": "System encountered an error during synthesis. Basic detection completed successfully, but advanced agronomic context is temporarily unavailable."
        }