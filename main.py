import os
import time
import secrets
import logging
from functools import wraps
from flask import Flask, request, jsonify, session, send_file, abort, render_template, redirect, url_for
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.exceptions import HTTPException
from dotenv import load_dotenv

load_dotenv()

from services.database_service import DatabaseService
from services.email_service import EmailService   
from routes.analytics_routes import analytics_blueprint
from utils.image_validator import validate_image_file

from agents.intent_agent import IntentAgent
from agents.pest_agent import PestDetectionAgent
from agents.rag_agent import KnowledgeRAGAgent
from agents.weather_agent import WeatherAgent
from agents.market_agent import MarketAgent
from agents.orchestrator_agent import OrchestratorAgent
from services.chatbot_service import ChatbotService

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = Flask(__name__)
_configured_secret = os.getenv("FLASK_SECRET_KEY")
if _configured_secret:
    app.secret_key = _configured_secret
else:
    # Random per-process key: sessions are unforgeable, but they reset on restart.
    app.secret_key = secrets.token_hex(32)
    logger.warning(
        "FLASK_SECRET_KEY is not set — using a random per-process key. "
        "Sessions will reset on every restart; set FLASK_SECRET_KEY in .env for stable sessions."
    )
# Server-side upload cap (10 MB) — matches the limit advertised in the UI (approved fix item 5).
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

app.register_blueprint(analytics_blueprint)

UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'static', 'uploads')
PDF_OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reports", "generated_pdfs")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PDF_OUTPUT_DIR, exist_ok=True)

db_service = DatabaseService()
email_service = EmailService()

# Agent availability flag: a failed init must surface as a clear 503 at request
# time instead of a NameError (approved fix item 1).
AGENTS_READY = False
INIT_ERROR = None
intent_agent = None
pest_agent = None
rag_agent = None
weather_agent = None
market_agent = None
orchestrator_agent = None
chatbot_service = None

logger.info("Initializing AgriSense Agents (This may take a moment for ML models)...")
try:
    intent_agent = IntentAgent()
    pest_agent = PestDetectionAgent()
    rag_agent = KnowledgeRAGAgent()
    weather_agent = WeatherAgent()
    market_agent = MarketAgent()
    
    orchestrator_agent = OrchestratorAgent(
        pest_agent=pest_agent,
        rag_agent=rag_agent,
        weather_agent=weather_agent,
        market_agent=market_agent
    )
    chatbot_service = ChatbotService()
    AGENTS_READY = True
    logger.info("All agents initialized successfully.")
except Exception as e:
    INIT_ERROR = str(e)
    logger.error(f"Error initializing agents: {str(e)}", exc_info=True)
    logger.error(
        "AgriSense agents failed to initialize — /api/analyze and /api/chat will "
        "return 503 until startup succeeds (check GROQ_API_KEY and model files)."
    )

def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function


@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')
        
        user = db_service.get_user_by_email(email)
        if user and check_password_hash(user['password'], password):
            session['user_id'] = user['id']
            session['email'] = user['email']
            session['username'] = user['username']
            session['location'] = user['location']
            return redirect(url_for('index'))
        else:
            return render_template('login.html', error="Invalid email or password.")
            
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username')
        email = request.form.get('email')
        password = request.form.get('password')
        location = request.form.get('location')
        
        if db_service.get_user_by_email(email):
            return render_template('register.html', error="Email already exists.")
            
        hashed_password = generate_password_hash(password)
        user_id = db_service.create_user(username, email, hashed_password, location)
        
        if user_id != -1:
            session['user_id'] = user_id
            session['email'] = email
            session['username'] = username
            session['location'] = location
            return redirect(url_for('index'))
        else:
            return render_template('register.html', error="Registration failed. Try again.")
            
    return render_template('register.html')

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))

@app.route('/')
def landing_page():
    """Renders the public landing page."""
    return render_template('landing.html')

@app.route('/dashboard')
@login_required
def index():
    """Renders the main diagnostic portal."""
    return render_template('dashboard.html', user=session)

@app.route('/history')
@login_required
def history():
    user_id = session['user_id']

    logger.info(f"[HISTORY] session user_id={user_id}")

    user_sessions = db_service.get_user_sessions(user_id)

    logger.info(f"[HISTORY] rows returned={len(user_sessions)}")
    logger.info(f"[HISTORY] data={user_sessions}")

    return render_template(
        'history.html',
        user=session,
        sessions=user_sessions
    )

@app.route('/admin')
@login_required
def admin_dashboard():
    """Renders the Analytics and Operations Dashboard."""
    return render_template('admin.html', user=session, is_admin=True)


@app.route('/api/analyze', methods=['POST'])
@login_required
def analyze_endpoint():
    """Main endpoint for processing farmer queries and crop images."""
    try:
        if not AGENTS_READY or orchestrator_agent is None:
            return jsonify({
                "error": "AgriSense AI agents are not available (startup failed). "
                         "Check server logs for details.",
                "detail": INIT_ERROR,
            }), 503

        query = request.form.get("query", "")
        # Crop is optional: when blank the AI-detected crop from the image is used
        # (approved AI-detected crop workflow).
        crop = request.form.get("crop", "")
        
        location = request.form.get("location", session.get("location", "Unknown"))
        user_email = request.form.get("email", session.get("email", ""))
        
        lat = float(request.form.get("lat", 0.0))
        lon = float(request.form.get("lon", 0.0))
        
        if 'image' not in request.files:
            return jsonify({"error": "No image provided."}), 400
        file = request.files['image']
        if file.filename == '':
            return jsonify({"error": "Empty image filename."}), 400
            
        filename = secure_filename(f"{int(time.time())}_{file.filename}")
        image_path = os.path.join(UPLOAD_FOLDER, filename)
        file.save(image_path)
        
        # Server-side validation: size, integrity and format (approved fix item 5).
        is_valid, validation_msg = validate_image_file(image_path, max_size_mb=10)
        if not is_valid:
            try:
                os.remove(image_path)
            except OSError:
                pass
            return jsonify({"error": validation_msg}), 400
        
        # With an image present the orchestrator runs the full diagnostic pipeline
        # (force_full_diagnostic), so IntentAgent routing would be overridden anyway —
        # skip the wasted LLM round-trip (approved fix item 10).
        intent_result = {
            "intent": "pest_disease",
            "activate_agents": ["pest", "rag", "weather", "market", "orchestrator"],
            "source": "image_pipeline",
        }
        active_agents = intent_result["activate_agents"]
        
        final_plan = orchestrator_agent.process(
            query=query,
            image_path=image_path,
            crop=crop,
            lat=lat,
            lon=lon,
            location=location,
            active_agents=active_agents,
            user_email=user_email,
            user_id=session['user_id']
        )
        
        # 5. Save to session for Chatbot context
        session["latest_diagnostic_plan"] = final_plan
        session.modified = True
        
        return jsonify(final_plan), 200

    except HTTPException:
        # Let Flask error handlers deal with HTTP errors (e.g. 413 upload cap).
        raise
    except Exception as e:
        logger.error(f"Analysis Error: {str(e)}", exc_info=True)
        return jsonify({"error": f"Internal server error: {str(e)}"}), 500

@app.route('/api/chat', methods=['POST'])
@login_required
def chat_endpoint():
    """Handles context-aware chatbot messages."""
    try:
        if not AGENTS_READY or chatbot_service is None:
            return jsonify({
                "reply": "The AgriSense AI assistant is not available right now "
                         "(startup failed). Please try again later."
            }), 503

        data = request.get_json()
        user_message = data.get("message", "").strip()
        
        if not user_message:
            return jsonify({"reply": "Message cannot be empty."}), 400
            
        session_context = session.get("latest_diagnostic_plan", {
            "detected_disease": "None active", 
            "clinical_advisory_paragraph": "General agricultural assistance mode."
        })
        
        if "chat_history" not in session:
            session["chat_history"] = []
            
        history = session["chat_history"]
        reply = chatbot_service.generate_reply(user_message, session_context, history)
        
        history.append({"role": "user", "content": user_message})
        history.append({"role": "assistant", "content": reply})
        
        session["chat_history"] = history[-20:]
        session.modified = True
        
        return jsonify({"reply": reply}), 200

    except Exception as e:
        logger.error(f"Chat API Error: {str(e)}")
        return jsonify({"reply": "An internal server error occurred while connecting to the AI."}), 500

@app.route('/report/download/<session_id>', methods=['GET'])
@login_required
def download_report(session_id):
    """Serves the generated PDF report to its owner only (approved fix item 6)."""
    safe_session_id = os.path.basename(session_id)
    
    # Ownership check: the session row must belong to the logged-in user.
    session_row = db_service.get_session_by_id(safe_session_id)
    if not session_row:
        abort(404, description="Report not found or has expired.")
    if int(session_row["user_id"]) != int(session["user_id"]):
        abort(403, description="You do not have access to this report.")
    
    file_name = f"agrisense_report_{safe_session_id}.pdf"
    file_path = os.path.join(PDF_OUTPUT_DIR, file_name)
    
    if os.path.exists(file_path):
        return send_file(
            file_path, 
            as_attachment=True, 
            download_name=file_name,
            mimetype='application/pdf'
        )
    else:
        return abort(404, description="Report not found or has expired.")


@app.errorhandler(413)
def handle_upload_too_large(_error):
    """JSON 413 for uploads exceeding MAX_CONTENT_LENGTH (approved fix item 5)."""
    return jsonify({"error": "Uploaded file is too large. Maximum allowed size is 10 MB."}), 413


if __name__ == '__main__':
    # Use gunicorn in production. This is for local dev.
    # FLASK_DEBUG=1 enables the Werkzeug debugger — never enable it in production.
    app.run(debug=os.getenv("FLASK_DEBUG", "0") == "1", host='0.0.0.0', port=5000)