import sqlite3
import json
import os
import logging
from typing import Dict, Any, Optional, List
from database.init_db import setup_database

logger = logging.getLogger(__name__)

class DatabaseService:
    """
    Handles all SQLite database operations for the AgriSense platform.
    Auto-initializes the database on first run.
    """
    def __init__(self, db_name="agrisense.db"):
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.db_path = os.path.join(base_dir, "database", db_name)
        
        # Auto-create tables if they don't exist
        if not os.path.exists(self.db_path):
            setup_database(self.db_path)

    def _get_connection(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    # --- CRUD OPERATIONS ---

    def create_user(self, username: str, email: str, password: str, location: str) -> int:
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "INSERT INTO users (username, email, password, location) VALUES (?, ?, ?, ?)",
                    (username, email, password, location)
                )
                return cursor.lastrowid
        except sqlite3.IntegrityError:
            logger.error(f"User with email {email} or username {username} already exists.")
            return -1

    def get_user_by_email(self, email: str) -> Optional[Dict[str, Any]]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM users WHERE email = ?", (email,))
            row = cursor.fetchone()
            return dict(row) if row else None

    def create_session(self, user_id: int, crop_type: str, image_path: str, disease_result: str, 
                       weather_risk: str, market_rec: str, action_plan: str) -> int:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """INSERT INTO sessions 
                   (user_id, crop_type, image_path, disease_result, weather_risk, market_rec, action_plan) 
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (user_id, crop_type, image_path, disease_result, weather_risk, market_rec, action_plan)
            )
            return cursor.lastrowid

    def update_session_pdf(self, session_id: int, pdf_path: str):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("UPDATE sessions SET pdf_path = ? WHERE id = ?", (pdf_path, session_id))

    def update_session_email_status(self, session_id: int, status: int):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("UPDATE sessions SET email_sent = ? WHERE id = ?", (status, session_id))

    def log_agent_execution(self, session_id: int, agent: str, input_summary: str, output_json: str, latency_ms: int):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO agent_logs (session_id, agent, input_summary, output_json, latency_ms) VALUES (?, ?, ?, ?, ?)",
                (session_id, agent, input_summary, output_json, latency_ms)
            )

    def get_session_by_id(self, session_id: int) -> Optional[Dict[str, Any]]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM sessions WHERE id = ?", (session_id,))
            row = cursor.fetchone()
            return dict(row) if row else None

    # --- ANALYTICS DASHBOARD QUERIES ---

    def get_agent_trigger_frequency(self) -> Dict[str, int]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT agent, COUNT(*) as count FROM agent_logs GROUP BY agent")
            return {row['agent']: row['count'] for row in cursor.fetchall()}

    def get_disease_distribution(self) -> Dict[str, int]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT disease_result FROM sessions")
            distribution = {}
            for row in cursor.fetchall():
                try:
                    data = json.loads(row['disease_result'])
                    disease = data.get('disease_class', 'Unknown')
                    distribution[disease] = distribution.get(disease, 0) + 1
                except Exception:
                    continue
            return distribution

    def get_risk_level_trend(self) -> Dict[str, int]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            # Fetch strictly from disease_result to avoid parsing action_plan plain text
            cursor.execute("SELECT disease_result FROM sessions")
            trend = {"Critical": 0, "High": 0, "Moderate": 0, "Low": 0, "Unknown": 0}
            
            for row in cursor.fetchall():
                if not row['disease_result']:
                    trend["Unknown"] += 1
                    continue
                    
                try:
                    data = json.loads(row['disease_result'])
                    
                    # Support both Pest Agent output ('risk_level') and Orchestrator/Test data ('overall_risk_level')
                    risk = data.get('risk_level') or data.get('overall_risk_level') or 'Unknown'
                    
                    # Normalize "Low / Uncertain" to exactly "Low"
                    if risk and 'Low' in risk:
                        risk = 'Low'
                        
                    if risk in trend:
                        trend[risk] += 1
                    else:
                        trend["Unknown"] += 1
                        
                except (json.JSONDecodeError, AttributeError):
                    trend["Unknown"] += 1
                    continue
                    
            return trend

    def get_query_volume_by_day(self) -> Dict[str, int]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT DATE(created_at) as day, COUNT(*) as count FROM sessions GROUP BY DATE(created_at) ORDER BY day ASC LIMIT 30")
            return {row['day']: row['count'] for row in cursor.fetchall()}

    def get_kpi_metrics(self) -> Dict[str, int]:
        """Fetches aggregated KPIs for the admin dashboard."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            metrics = {"total_sessions": 0, "total_reports": 0, "total_emails": 0, "total_agent_executions": 0}
            
            cursor.execute("SELECT COUNT(*) as count FROM sessions")
            metrics["total_sessions"] = cursor.fetchone()['count']
            
            cursor.execute("SELECT COUNT(*) as count FROM sessions WHERE pdf_path IS NOT NULL AND pdf_path != ''")
            metrics["total_reports"] = cursor.fetchone()['count']
            
            cursor.execute("SELECT COUNT(*) as count FROM sessions WHERE email_sent = 1")
            metrics["total_emails"] = cursor.fetchone()['count']
            
            cursor.execute("SELECT COUNT(*) as count FROM agent_logs")
            metrics["total_agent_executions"] = cursor.fetchone()['count']
            
            return 
# ... existing code ...
    def get_query_volume_by_day(self) -> Dict[str, int]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT DATE(created_at) as day, COUNT(*) as count FROM sessions GROUP BY DATE(created_at) ORDER BY day ASC LIMIT 30")
            return {row['day']: row['count'] for row in cursor.fetchall()}

    def get_user_sessions(self, user_id: int) -> list:
        """Fetches and parses all diagnostic sessions for a specific user."""
        import json
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM sessions WHERE user_id = ? ORDER BY created_at DESC", (user_id,))
            
            sessions = []
            for row in cursor.fetchall():
                try:
                    action_plan = json.loads(row['action_plan']) if row['action_plan'] else {}
                    disease_data = json.loads(row['disease_result']) if row['disease_result'] else {}
                    
                    risk = action_plan.get("overall_risk_level", disease_data.get("risk_level", "Unknown"))
                    disease = action_plan.get("detected_disease", disease_data.get("disease_class", "Unknown"))
                    
                    sessions.append({
                        "id": row['id'],
                        "crop_type": row['crop_type'],
                        "disease": disease.replace("_", " "),
                        "risk_level": risk,
                        "date": row['created_at'].split(" ")[0], # Extract YYYY-MM-DD
                        "has_pdf": bool(row['pdf_path'])
                    })
                except Exception as e:
                    pass # Skip corrupted rows
            return sessions

    def get_kpi_metrics(self) -> Dict[str, int]:
        """Fetches aggregated KPIs for the admin dashboard."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            metrics = {"total_sessions": 0, "total_reports": 0, "total_emails": 0, "total_agent_executions": 0}
            
            cursor.execute("SELECT COUNT(*) as count FROM sessions")
            metrics["total_sessions"] = cursor.fetchone()['count']
            
            cursor.execute("SELECT COUNT(*) as count FROM sessions WHERE pdf_path IS NOT NULL AND pdf_path != ''")
            metrics["total_reports"] = cursor.fetchone()['count']
            
            cursor.execute("SELECT COUNT(*) as count FROM sessions WHERE email_sent = 1")
            metrics["total_emails"] = cursor.fetchone()['count']
            
            cursor.execute("SELECT COUNT(*) as count FROM agent_logs")
            metrics["total_agent_executions"] = cursor.fetchone()['count']
            
            return metrics