import os
import datetime
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import requests
import bcrypt
import joblib
import pandas as pd
from flask import Flask, jsonify, request, render_template, redirect, url_for, flash
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user

app = Flask(__name__)
app.config['SECRET_KEY'] = 'super-secret-key-space-pantry-99'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///pantry.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

# ---------------------------------------------------------------------------
# Email (Gmail SMTP) Configuration
# ---------------------------------------------------------------------------
app.config['MAIL_USERNAME']    = os.environ.get('MAIL_USERNAME', 'youremail@gmail.com')
app.config['MAIL_APP_PASSWORD'] = os.environ.get('MAIL_APP_PASSWORD', '')
app.config['MAIL_SERVER'] = 'smtp.gmail.com'
app.config['MAIL_PORT']   = 587

db = SQLAlchemy(app)

# ---------------------------------------------------------------------------
# Flask-Login Configuration
# ---------------------------------------------------------------------------
login_manager = LoginManager()
login_manager.login_view = 'login'
login_manager.init_app(app)

# ---------------------------------------------------------------------------
# Spoonacular API Config
# ---------------------------------------------------------------------------
SPOONACULAR_API_KEY  = "897d630d4dff4598bc451d1fefbc07a9"
SPOONACULAR_BASE_URL = "https://api.spoonacular.com/recipes/findByIngredients"

# ---------------------------------------------------------------------------
# ML Model — Load once at startup (lazy: only if file exists)
# ---------------------------------------------------------------------------
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "shelf_model.pkl")
_ml_pkg    = None   # loaded on first use

def _load_model():
    """Load the shelf-life ML model (once). Returns None if not trained yet."""
    global _ml_pkg
    if _ml_pkg is None and os.path.exists(MODEL_PATH):
        try:
            _ml_pkg = joblib.load(MODEL_PATH)
        except Exception as e:
            print(f"[WARN] Could not load ML model: {e}")
    return _ml_pkg

def ml_predict(category: str, sales_volume=0, inventory_turnover=0,
               stock_quantity=0, unit_price=5.0) -> dict:
    """
    Predict shelf life in days for a grocery item by category.
    Falls back to category average stored in model if individual prediction fails.
    Returns dict with keys: predicted_days, category_avg_days, mae_days, categories
    """
    pkg = _load_model()
    if pkg is None:
        return {"error": "Model not trained yet. Run train_model.py first."}

    le       = pkg["label_encoder"]
    model    = pkg["model"]
    features = pkg["features"]
    cat_stats = pkg.get("category_stats", {})
    known_cats = list(le.classes_)

    if category not in known_cats:
        return {
            "error": f"Unknown category '{category}'.",
            "known_categories": known_cats
        }

    cat_enc = int(le.transform([category])[0])
    row = pd.DataFrame(
        [[cat_enc, sales_volume, inventory_turnover, stock_quantity, unit_price]],
        columns=features
    )
    predicted = int(round(float(model.predict(row)[0])))
    predicted = max(1, predicted)   # at least 1 day

    cat_avg = round(cat_stats.get("mean", {}).get(category, predicted))

    return {
        "category":         category,
        "predicted_days":   predicted,
        "category_avg_days": cat_avg,
        "mae_days":         pkg.get("mae_days", None),
        "known_categories": known_cats,
    }

# ---------------------------------------------------------------------------
# Database Models
# ---------------------------------------------------------------------------
class User(UserMixin, db.Model):
    id            = db.Column(db.Integer, primary_key=True)
    username      = db.Column(db.String(150), unique=True, nullable=False)
    email         = db.Column(db.String(150), unique=True, nullable=True)
    password_hash = db.Column(db.String(256), nullable=False)
    items         = db.relationship('PantryItem', backref='owner', lazy=True, cascade="all, delete-orphan")

class PantryItem(db.Model):
    id          = db.Column(db.Integer, primary_key=True)
    item_name   = db.Column(db.String(100), nullable=False)
    quantity    = db.Column(db.String(50), nullable=False)
    expiry_date = db.Column(db.String(20), nullable=False)
    user_id     = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)

class ContactMessage(db.Model):
    id         = db.Column(db.Integer, primary_key=True)
    name       = db.Column(db.String(150), nullable=False)
    email      = db.Column(db.String(150), nullable=False)
    message    = db.Column(db.Text, nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.datetime.utcnow)

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# ---------------------------------------------------------------------------
# Expiry Calculation Helpers
# ---------------------------------------------------------------------------
def compute_status(expiry_date_str):
    try:
        expiry = datetime.date.fromisoformat(expiry_date_str)
    except ValueError:
        return "Unknown", None
    today = datetime.date.today()
    days_remaining = (expiry - today).days
    if days_remaining < 0:
        status = "Expired"
    elif days_remaining <= 2:
        status = "Expiring Soon"
    else:
        status = "Fresh"
    return status, days_remaining

def enrich_item(item):
    status, days_remaining = compute_status(item.expiry_date)
    return {
        "id":            item.id,
        "item_name":     item.item_name,
        "quantity":      item.quantity,
        "expiry_date":   item.expiry_date,
        "status":        status,
        "days_remaining": days_remaining,
    }

# ---------------------------------------------------------------------------
# Email Helper (Gmail SMTP)
# ---------------------------------------------------------------------------
def send_expiry_email(to_email, username, expiring_items, expired_items):
    if not app.config['MAIL_APP_PASSWORD']:
        return False, "Email not configured. Set MAIL_USERNAME and MAIL_APP_PASSWORD env vars."
    if not expiring_items and not expired_items:
        return False, "No expiring or expired items to report."

    rows = ""
    for i in expiring_items:
        rows += f"<tr><td style='padding:8px;border-bottom:1px solid #eee;'>{i['item_name']}</td><td style='padding:8px;border-bottom:1px solid #eee;'>{i['quantity']}</td><td style='padding:8px;border-bottom:1px solid #eee;color:#a0450a;'>Expires {i['expiry_date']}</td></tr>"
    for i in expired_items:
        rows += f"<tr><td style='padding:8px;border-bottom:1px solid #eee;'>{i['item_name']}</td><td style='padding:8px;border-bottom:1px solid #eee;'>{i['quantity']}</td><td style='padding:8px;border-bottom:1px solid #eee;color:#c1392b;'>Expired {i['expiry_date']}</td></tr>"

    html_body = f"""
    <div style="font-family:Arial,sans-serif;max-width:600px;margin:0 auto;">
      <div style="background:linear-gradient(135deg,#1f3a24,#3a5a40);padding:1.25rem;border-radius:10px 10px 0 0;">
        <h2 style="color:#fff;margin:0;">🥦 Smart Pantry Planner</h2>
      </div>
      <div style="border:1px solid #d6cfc3;border-top:none;border-radius:0 0 10px 10px;padding:1.25rem;">
        <p>Hi {username},</p>
        <p>These pantry items need your attention:</p>
        <table style="width:100%;border-collapse:collapse;margin-top:0.75rem;">
          <thead><tr style="background:#f0ebe0;text-align:left;">
            <th style="padding:8px;">Item</th><th style="padding:8px;">Quantity</th><th style="padding:8px;">Status</th>
          </tr></thead>
          <tbody>{rows}</tbody>
        </table>
        <p style="margin-top:1rem;">Log in to Smart Pantry Planner to get AI recipe ideas before they expire!</p>
        <p style="color:#9aab9d;font-size:0.75rem;margin-top:1.5rem;">You requested this expiry check from Smart Pantry Planner.</p>
      </div>
    </div>
    """

    msg = MIMEMultipart('alternative')
    msg['Subject'] = "⚠️ Smart Pantry Planner – Items Expiring Soon!"
    msg['From']    = f"Smart Pantry Planner <{app.config['MAIL_USERNAME']}>"
    msg['To']      = to_email
    msg.attach(MIMEText(html_body, 'html'))

    try:
        server = smtplib.SMTP(app.config['MAIL_SERVER'], app.config['MAIL_PORT'])
        server.starttls()
        server.login(app.config['MAIL_USERNAME'], app.config['MAIL_APP_PASSWORD'])
        server.sendmail(app.config['MAIL_USERNAME'], to_email, msg.as_string())
        server.quit()
        return True, "Email sent successfully!"
    except Exception as e:
        return False, f"Failed to send email: {e}"

# ---------------------------------------------------------------------------
# Authentication Routes
# ---------------------------------------------------------------------------
@app.route("/register", methods=["GET", "POST"])
def register():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        email    = request.form.get("email", "").strip()
        password = request.form.get("password", "")

        if not username or not password or not email:
            flash("All fields are required!", "error")
            return render_template("register.html")

        if User.query.filter_by(username=username).first():
            flash("Username already exists!", "error")
            return render_template("register.html")

        if User.query.filter_by(email=email).first():
            flash("Email already registered!", "error")
            return render_template("register.html")

        hashed_pw = bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt()).decode('utf-8')
        db.session.add(User(username=username, email=email, password_hash=hashed_pw))
        db.session.commit()
        flash("Registration successful! Please login.", "success")
        return redirect(url_for('login'))

    return render_template("register.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        user = User.query.filter_by(username=username).first()
        if user and bcrypt.checkpw(password.encode('utf-8'), user.password_hash.encode('utf-8')):
            login_user(user)
            return redirect(url_for('dashboard'))
        flash("Invalid username or password!", "error")
        return render_template("login.html")
    return render_template("login.html")

@app.route("/logout")
@login_required
def logout():
    logout_user()
    return redirect(url_for('home'))

# ---------------------------------------------------------------------------
# Public Pages
# ---------------------------------------------------------------------------
@app.route("/")
def home():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    return render_template("landing.html")

@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/contact", methods=["GET", "POST"])
def contact():
    if request.method == "POST":
        name    = request.form.get("name", "").strip()
        email   = request.form.get("email", "").strip()
        message = request.form.get("message", "").strip()
        if not name or not email or not message:
            flash("Please fill in all fields.", "error")
            return render_template("contact.html")
        db.session.add(ContactMessage(name=name, email=email, message=message))
        db.session.commit()
        flash("Thanks for reaching out! We'll get back to you soon.", "success")
        return redirect(url_for('contact'))
    return render_template("contact.html")

@app.route("/dashboard")
@login_required
def dashboard():
    return render_template("index.html", name=current_user.username)

# ---------------------------------------------------------------------------
# Email Expiry Alert
# ---------------------------------------------------------------------------
@app.route("/api/send-expiry-alert", methods=["POST"])
@login_required
def send_expiry_alert():
    if not current_user.email:
        return jsonify({"error": "No email address on file for your account."}), 400
    user_items   = PantryItem.query.filter_by(user_id=current_user.id).all()
    enriched     = [enrich_item(i) for i in user_items]
    expiring     = [i for i in enriched if i["status"] == "Expiring Soon"]
    expired      = [i for i in enriched if i["status"] == "Expired"]
    success, msg = send_expiry_email(current_user.email, current_user.username, expiring, expired)
    if success:
        return jsonify({"message": msg}), 200
    return jsonify({"error": msg}), 400

# ---------------------------------------------------------------------------
# Inventory APIs
# ---------------------------------------------------------------------------
@app.route("/api/inventory", methods=["GET"])
@login_required
def get_inventory():
    user_items = PantryItem.query.filter_by(user_id=current_user.id).all()
    return jsonify([enrich_item(i) for i in user_items])

@app.route("/api/inventory", methods=["POST"])
@login_required
def add_inventory():
    data        = request.get_json(force=True)
    item_name   = (data.get("item_name")   or "").strip()
    quantity    = (data.get("quantity")    or "").strip()
    expiry_date = (data.get("expiry_date") or "").strip()

    if not item_name or not quantity or not expiry_date:
        return jsonify({"error": "All fields are required."}), 400
    try:
        datetime.date.fromisoformat(expiry_date)
    except ValueError:
        return jsonify({"error": "Expiry date must be YYYY-MM-DD."}), 400

    new_item = PantryItem(item_name=item_name, quantity=quantity,
                          expiry_date=expiry_date, user_id=current_user.id)
    db.session.add(new_item)
    db.session.commit()
    return jsonify(enrich_item(new_item)), 201

@app.route("/api/inventory/<int:item_id>", methods=["DELETE"])
@login_required
def delete_inventory(item_id):
    item = PantryItem.query.filter_by(id=item_id, user_id=current_user.id).first()
    if not item:
        return jsonify({"error": "Item not found."}), 404
    db.session.delete(item)
    db.session.commit()
    return jsonify({"message": "Item deleted successfully."}), 200

# ---------------------------------------------------------------------------
# ★ NEW: /api/predict — ML Shelf Life Prediction
# ---------------------------------------------------------------------------
@app.route("/api/predict", methods=["POST"])
@login_required
def predict_shelf_life():
    """
    POST /api/predict
    Body (JSON):
      {
        "category":            "Dairy",          # required
        "sales_volume":        20,               # optional, default 0
        "inventory_turnover":  5,                # optional, default 0
        "stock_quantity":      100,              # optional, default 0
        "unit_price":          3.50             # optional, default 5.0
      }

    Response:
      {
        "category":           "Dairy",
        "predicted_days":     125,
        "category_avg_days":  126,
        "suggested_expiry":   "2026-10-18",   # today + predicted_days
        "mae_days":           73.1,
        "known_categories":   [...],
        "message":            "Dairy items last ~125 days on average."
      }
    """
    data = request.get_json(force=True)

    category           = (data.get("category") or "").strip()
    sales_volume       = float(data.get("sales_volume",       0) or 0)
    inventory_turnover = float(data.get("inventory_turnover", 0) or 0)
    stock_quantity     = float(data.get("stock_quantity",     0) or 0)
    unit_price         = float(data.get("unit_price",       5.0) or 5.0)

    if not category:
        return jsonify({"error": "category is required."}), 400

    result = ml_predict(
        category=category,
        sales_volume=sales_volume,
        inventory_turnover=inventory_turnover,
        stock_quantity=stock_quantity,
        unit_price=unit_price,
    )

    if "error" in result:
        return jsonify(result), 400

    # Compute suggested expiry date = today + predicted_days
    suggested_expiry = (
        datetime.date.today() + datetime.timedelta(days=result["predicted_days"])
    ).isoformat()

    result["suggested_expiry"] = suggested_expiry
    result["message"] = (
        f"{category} items typically last ~{result['predicted_days']} days "
        f"(category average: {result['category_avg_days']} days). "
        f"Suggested expiry date: {suggested_expiry}."
    )
    return jsonify(result), 200

# ---------------------------------------------------------------------------
# ★ NEW: /api/predict/categories — list available categories for the dropdown
# ---------------------------------------------------------------------------
@app.route("/api/predict/categories", methods=["GET"])
@login_required
def predict_categories():
    """Returns list of ML model categories so the frontend can build a dropdown."""
    pkg = _load_model()
    if pkg is None:
        return jsonify({"error": "Model not trained yet. Run train_model.py first.",
                        "categories": []}), 200
    cats = list(pkg["label_encoder"].classes_)
    avg  = pkg.get("category_stats", {}).get("mean", {})
    return jsonify({
        "categories": cats,
        "category_averages": {c: round(avg.get(c, 0)) for c in cats},
        "mae_days": pkg.get("mae_days"),
    }), 200

# ---------------------------------------------------------------------------
# Spoonacular Recommendation Route
# ---------------------------------------------------------------------------
@app.route("/api/recommend", methods=["GET"])
@login_required
def recommend():
    user_items       = PantryItem.query.filter_by(user_id=current_user.id).all()
    enriched         = [enrich_item(i) for i in user_items]
    valid_ingredients = [i["item_name"].strip() for i in enriched if i["status"] != "Expired"]
    expiring_soon_set = {i["item_name"].strip().lower() for i in enriched if i["status"] == "Expiring Soon"}

    if not valid_ingredients:
        return jsonify({"expiring_items": [], "recommendations": [], "other_recipes": []})

    params = {
        "ingredients": ",".join(valid_ingredients),
        "number": 4, "ranking": 1,
        "apiKey": SPOONACULAR_API_KEY
    }

    recommendations = []
    other_recipes   = []

    try:
        res = requests.get(SPOONACULAR_BASE_URL, params=params, timeout=6)
        if res.status_code == 200:
            for recipe in res.json():
                used_ings    = [ing["name"] for ing in recipe.get("usedIngredients", [])]
                missed_ings  = [ing["name"] for ing in recipe.get("missedIngredients", [])]
                matched_exp  = [ing for ing in used_ings if ing.lower() in expiring_soon_set]
                payload = {
                    "id":          recipe.get("id"),
                    "name":        recipe.get("title"),
                    "image":       recipe.get("image"),
                    "ingredients": [i.title() for i in (used_ings + missed_ings)],
                    "missed_list": [i.title() for i in missed_ings],
                    "description": f"Uses {recipe.get('usedIngredientCount')} pantry items. Missing: {recipe.get('missedIngredientCount')}",
                }
                if matched_exp:
                    payload["save_message"] = "Saves your expiring item!"
                    recommendations.append(payload)
                else:
                    other_recipes.append(payload)
    except Exception as e:
        print(f"Spoonacular Error: {e}")

    return jsonify({
        "expiring_items":  [i["item_name"] for i in enriched if i["status"] == "Expiring Soon"],
        "recommendations": recommendations,
        "other_recipes":   other_recipes,
    })

if __name__ == "__main__":
    with app.app_context():
        db.create_all()
    app.run(debug=True)
