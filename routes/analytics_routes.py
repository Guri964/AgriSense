import json
from functools import wraps
from flask import Blueprint, jsonify, session
from services.database_service import DatabaseService
import logging

logger = logging.getLogger(__name__)
analytics_blueprint = Blueprint('analytics', __name__)

db = DatabaseService()

def api_login_required(f):
    """401 JSON guard for the analytics API (approved fix item 6).
    Defined locally to avoid a circular import with main.py."""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not session.get("user_id"):
            return jsonify({"error": "Authentication required."}), 401
        return f(*args, **kwargs)
    return decorated_function

@analytics_blueprint.route('/api/analytics/stats', methods=['GET'])
@api_login_required
def get_dashboard_stats():
    """
    Supplies the frontend Chart.js dashboards with aggregated platform metrics
    directly from the SQLite database.
    """
    try:
        with db._get_connection() as conn:
            # We use row_factory in the service, but let's ensure it here just in case
            conn.row_factory = getattr(conn, 'row_factory', None) 
            cursor = conn.cursor()

            # 1. KPIs
            total_scans = cursor.execute("SELECT COUNT(*) as c FROM sessions").fetchone()['c']
            total_reports = cursor.execute("SELECT COUNT(*) as c FROM sessions WHERE pdf_path IS NOT NULL").fetchone()['c']
            total_users = cursor.execute("SELECT COUNT(*) as c FROM users").fetchone()['c']
            critical_alerts = cursor.execute("SELECT COUNT(*) as c FROM sessions WHERE email_sent = 1").fetchone()['c']

            # 2. Disease Distribution
            cursor.execute("SELECT disease_result FROM sessions WHERE disease_result IS NOT NULL")
            disease_dist = {}
            for row in cursor.fetchall():
                try:
                    res = json.loads(row['disease_result'])
                    d_name = res.get('disease_class', 'Unknown')
                    # Clean up the name for the chart (remove ___ and _)
                    d_name_clean = d_name.replace("___", " ").replace("_", " ")
                    disease_dist[d_name_clean] = disease_dist.get(d_name_clean, 0) + 1
                except: pass

            # 3. Risk Distribution & Recent Activity
            cursor.execute('''
                SELECT s.id, u.username, u.location, s.disease_result, s.action_plan, s.created_at
                FROM sessions s
                JOIN users u ON s.user_id = u.id
                ORDER BY s.created_at DESC
            ''')
            
            risk_dist = {"Critical": 0, "High": 0, "Moderate": 0, "Low": 0}
            recent_activity = []
            
            for idx, row in enumerate(cursor.fetchall()):
                try:
                    act_plan = json.loads(row['action_plan']) if row['action_plan'] else {}
                    dis_res = json.loads(row['disease_result']) if row['disease_result'] else {}
                    
                    risk = act_plan.get("overall_risk_level", dis_res.get("risk_level", "Low"))
                    pathology = dis_res.get("disease_class", "Unknown").replace("___", " ").replace("_", " ")
                    
                    # Tally Risk
                    if risk in risk_dist:
                        risk_dist[risk] += 1
                    elif risk != "Unknown":
                        risk_dist[risk] = 1
                        
                    # Add to recent activity table (top 15)
                    if idx < 15: 
                        recent_activity.append({
                            "id": row['id'],
                            "user": row['username'],
                            "location": row['location'],
                            "pathology": pathology,
                            "risk": risk,
                            "date": row['created_at'].split(" ")[0] # Just the date part
                        })
                except: pass

            # 4. Agent Frequency
            cursor.execute("SELECT agent, COUNT(*) as c FROM agent_logs GROUP BY agent")
            agent_freq = {row['agent']: row['c'] for row in cursor.fetchall()}

            # 5. Query Volume (Last 7 days)
            cursor.execute('''
                SELECT DATE(created_at) as date, COUNT(*) as c 
                FROM sessions 
                GROUP BY DATE(created_at) 
                ORDER BY date DESC LIMIT 7
            ''')
            trend_rows = cursor.fetchall()
            
            # Reverse them so the oldest date is first on the left of the chart
            trend_labels = [row['date'] for row in reversed(trend_rows)]
            trend_values = [row['c'] for row in reversed(trend_rows)]

            # Construct the exact JSON payload the frontend expects
            payload = {
                "total_scans": total_scans,
                "total_reports": total_reports,
                "critical_alerts": critical_alerts,
                "total_users": total_users,
                "disease_distribution": disease_dist,
                "risk_distribution": risk_dist,
                "agent_frequency": agent_freq,
                "query_volume_trend": {"labels": trend_labels, "values": trend_values},
                "recent_activity": recent_activity
            }
            
            return jsonify(payload), 200

    except Exception as e:
        logger.error(f"Analytics Data Generation Error: {str(e)}", exc_info=True)
        return jsonify({"error": str(e)}), 500