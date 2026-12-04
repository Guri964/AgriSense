import os
import time
import logging
from functools import wraps
from flask import Flask, request, jsonify, session, send_file, abort, render_template, redirect, url_for
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash
from dotenv import load_dotenv

load_dotenv()

from services.database_service import DatabaseService
from services.email_service import EmailService   
from routes.analytics_routes import analytics_blueprint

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
app.secret_key = os.getenv("FLASK_SECRET_KEY", "agrisense_super_secret_key_2026")

app.register_blueprint(analytics_blueprint)

UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'static', 'uploads')
PDF_OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reports", "generated_pdfs")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PDF_OUTPUT_DIR, exist_ok=True)

db_service = DatabaseService()
email_service = EmailService()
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
    logger.info("All agents initialized successfully.")
except Exception as e:
    logger.error(f"Error initializing agents: {str(e)}")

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
        query = request.form.get("query", "")
        crop = request.form.get("crop", "Unknown")
        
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
        
        intent_result = intent_agent.process(query)
        active_agents = intent_result.get("activate_agents", ["pest", "rag", "weather", "market", "orchestrator"])
        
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

    except Exception as e:
        logger.error(f"Analysis Error: {str(e)}", exc_info=True)
        return jsonify({"error": f"Internal server error: {str(e)}"}), 500

@app.route('/api/chat', methods=['POST'])
@login_required
def chat_endpoint():
    """Handles context-aware chatbot messages."""
    try:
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
def download_report(session_id):
    """Serves the generated PDF report."""
    safe_session_id = os.path.basename(session_id)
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


if __name__ == '__main__':
    # Use gunicorn in production. This is for local dev.
    app.run(debug=True, host='0.0.0.0', port=5000)