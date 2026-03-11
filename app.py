"""
Insurance Fraud Detection System - Flask Application
"""

import os, io, csv, json
from datetime import datetime, timedelta
from functools import wraps

from flask import (Flask, render_template, request, redirect, url_for,
                   flash, session, jsonify, make_response, send_file)
from flask_sqlalchemy import SQLAlchemy
from flask_login import (LoginManager, UserMixin, login_user, logout_user,
                         login_required, current_user)
from werkzeug.security import generate_password_hash, check_password_hash
import numpy as np
import joblib

# ─────────────────────────────────────────────
# APP SETUP
# ─────────────────────────────────────────────
app = Flask(__name__)
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'fraud-detect-secret-2024-xyz')
app.config['SQLALCHEMY_DATABASE_URI'] = os.environ.get(
    'DATABASE_URL',
    'mysql+pymysql://root:password@localhost/insurance_fraud_db'
)
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)
login_manager = LoginManager(app)
login_manager.login_view = 'login'
login_manager.login_message_category = 'info'

# ─────────────────────────────────────────────
# LOAD ML MODEL
# ─────────────────────────────────────────────
model_artifacts = None
try:
    model_artifacts = joblib.load('models/fraud_model.pkl')
    print(f"✓ Model loaded: {model_artifacts['model_name']}")
except Exception as e:
    print(f"⚠ Model not found. Run train_model.py first. Error: {e}")


# ─────────────────────────────────────────────
# DATABASE MODELS
# ─────────────────────────────────────────────
class User(UserMixin, db.Model):
    __tablename__ = 'users'
    id            = db.Column(db.Integer, primary_key=True)
    username      = db.Column(db.String(80), unique=True, nullable=False)
    email         = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(256), nullable=False)
    role          = db.Column(db.Enum('admin', 'staff'), default='staff')
    full_name     = db.Column(db.String(100))
    created_at    = db.Column(db.DateTime, default=datetime.utcnow)
    is_active     = db.Column(db.Boolean, default=True)

    def set_password(self, p): self.password_hash = generate_password_hash(p)
    def check_password(self, p): return check_password_hash(self.password_hash, p)


class Claim(db.Model):
    __tablename__  = 'claims'
    id             = db.Column(db.Integer, primary_key=True)
    claim_id       = db.Column(db.String(20), unique=True, nullable=False)
    policy_holder_name  = db.Column(db.String(100), nullable=False)
    policy_holder_email = db.Column(db.String(120))
    policy_holder_phone = db.Column(db.String(20))
    claim_amount   = db.Column(db.Numeric(12, 2), nullable=False)
    claim_date     = db.Column(db.Date, nullable=False)
    policy_type    = db.Column(db.Enum('Auto', 'Health', 'Property', 'Life', 'Travel'))
    accident_description = db.Column(db.Text)
    location       = db.Column(db.String(200))
    previous_claims= db.Column(db.Integer, default=0)
    age            = db.Column(db.Integer)
    gender         = db.Column(db.Enum('Male', 'Female', 'Other'))
    marital_status = db.Column(db.Enum('Single', 'Married', 'Divorced', 'Widowed'))
    vehicle_age    = db.Column(db.Integer, default=0)
    incident_severity    = db.Column(db.Enum('Minor', 'Major', 'Total Loss'), default='Minor')
    authorities_contacted= db.Column(db.Boolean, default=False)
    witnesses      = db.Column(db.Integer, default=0)
    # ML results
    fraud_prediction  = db.Column(db.Enum('Fraudulent', 'Legitimate'))
    fraud_probability = db.Column(db.Numeric(5, 4))
    risk_level        = db.Column(db.Enum('Low', 'Medium', 'High', 'Critical'))
    # Management
    status       = db.Column(db.Enum('Pending', 'Under Investigation', 'Approved', 'Rejected'), default='Pending')
    reviewed_by  = db.Column(db.Integer, db.ForeignKey('users.id'))
    reviewed_at  = db.Column(db.DateTime)
    notes        = db.Column(db.Text)
    submitted_by = db.Column(db.Integer, db.ForeignKey('users.id'))
    created_at   = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at   = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


@login_manager.user_loader
def load_user(uid): return User.query.get(int(uid))


def admin_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if not current_user.is_authenticated or current_user.role != 'admin':
            flash('Admin access required.', 'danger')
            return redirect(url_for('dashboard'))
        return f(*args, **kwargs)
    return decorated


# ─────────────────────────────────────────────
# ML PREDICTION HELPER
# ─────────────────────────────────────────────
POLICY_MAP    = {'Auto': 0, 'Health': 1, 'Life': 2, 'Property': 3, 'Travel': 4}
GENDER_MAP    = {'Female': 0, 'Male': 1, 'Other': 2}
MARITAL_MAP   = {'Divorced': 0, 'Married': 1, 'Single': 2, 'Widowed': 3}
SEVERITY_MAP  = {'Minor': 1, 'Major': 2, 'Total Loss': 3}

def predict_fraud(claim_data):
    if not model_artifacts:
        return {'prediction': 'Unknown', 'probability': 0.5, 'risk_level': 'Medium'}

    model       = model_artifacts['model']
    scaler      = model_artifacts['scaler']
    feat_cols   = model_artifacts['feature_cols']

    features = np.array([[
        float(claim_data.get('claim_amount', 0)),
        int(claim_data.get('previous_claims', 0)),
        int(claim_data.get('age', 35)),
        int(claim_data.get('vehicle_age', 0)),
        int(claim_data.get('witnesses', 0)),
        SEVERITY_MAP.get(claim_data.get('incident_severity', 'Minor'), 1),
        1 if claim_data.get('authorities_contacted') else 0,
        int(claim_data.get('months_as_customer', 24)),
        float(claim_data.get('policy_annual_premium', 900)),
        float(claim_data.get('umbrella_limit', 0)),
        float(claim_data.get('capital_gains', 0)),
        float(claim_data.get('capital_loss', 0)),
        float(claim_data.get('claim_amount', 0)) * 0.3,   # injury_claim approx
        float(claim_data.get('claim_amount', 0)) * 0.35,  # property_claim approx
        float(claim_data.get('claim_amount', 0)) * 0.35,  # vehicle_claim approx
        POLICY_MAP.get(claim_data.get('policy_type', 'Auto'), 0),
        GENDER_MAP.get(claim_data.get('gender', 'Male'), 1),
        MARITAL_MAP.get(claim_data.get('marital_status', 'Single'), 2),
    ]])

    model_name = model_artifacts.get('model_name', '')
    if scaler and 'Logistic' in model_name:
        features = scaler.transform(features)

    prob       = model.predict_proba(features)[0][1]
    prediction = 'Fraudulent' if prob >= 0.5 else 'Legitimate'

    if prob < 0.3:     risk = 'Low'
    elif prob < 0.5:   risk = 'Medium'
    elif prob < 0.75:  risk = 'High'
    else:              risk = 'Critical'

    return {'prediction': prediction, 'probability': round(float(prob), 4), 'risk_level': risk}


def generate_claim_id():
    import random, string
    prefix = 'CLM'
    ts     = datetime.now().strftime('%Y%m')
    rnd    = ''.join(random.choices(string.digits, k=5))
    return f"{prefix}{ts}{rnd}"


# ─────────────────────────────────────────────
# ROUTES - AUTH
# ─────────────────────────────────────────────
@app.route('/')
def index():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    return redirect(url_for('login'))


@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        remember = request.form.get('remember') == 'on'
        user = User.query.filter_by(username=username).first()
        if user and user.check_password(password) and user.is_active:
            login_user(user, remember=remember)
            flash(f'Welcome back, {user.full_name or user.username}!', 'success')
            return redirect(request.args.get('next') or url_for('dashboard'))
        flash('Invalid username or password.', 'danger')
    return render_template('login.html')


@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username   = request.form.get('username', '').strip()
        email      = request.form.get('email', '').strip()
        full_name  = request.form.get('full_name', '').strip()
        password   = request.form.get('password', '')
        confirm    = request.form.get('confirm_password', '')
        role       = request.form.get('role', 'staff')

        if password != confirm:
            flash('Passwords do not match.', 'danger')
            return render_template('register.html')
        if User.query.filter_by(username=username).first():
            flash('Username already exists.', 'danger')
            return render_template('register.html')
        if User.query.filter_by(email=email).first():
            flash('Email already registered.', 'danger')
            return render_template('register.html')

        user = User(username=username, email=email, full_name=full_name, role=role)
        user.set_password(password)
        db.session.add(user)
        db.session.commit()
        flash('Account created! Please log in.', 'success')
        return redirect(url_for('login'))
    return render_template('register.html')


@app.route('/logout')
@login_required
def logout():
    logout_user()
    flash('You have been logged out.', 'info')
    return redirect(url_for('login'))


# ─────────────────────────────────────────────
# ROUTES - DASHBOARD
# ─────────────────────────────────────────────
@app.route('/dashboard')
@login_required
def dashboard():
    total_claims   = Claim.query.count()
    fraud_claims   = Claim.query.filter_by(fraud_prediction='Fraudulent').count()
    legit_claims   = Claim.query.filter_by(fraud_prediction='Legitimate').count()
    pending_claims = Claim.query.filter_by(status='Pending').count()
    under_inv      = Claim.query.filter_by(status='Under Investigation').count()

    # Monthly trend (last 6 months)
    monthly_data = []
    for i in range(5, -1, -1):
        dt      = datetime.now() - timedelta(days=30 * i)
        month   = dt.strftime('%b %Y')
        m_total = Claim.query.filter(
            db.extract('month', Claim.created_at) == dt.month,
            db.extract('year',  Claim.created_at) == dt.year
        ).count()
        m_fraud = Claim.query.filter(
            db.extract('month', Claim.created_at) == dt.month,
            db.extract('year',  Claim.created_at) == dt.year,
            Claim.fraud_prediction == 'Fraudulent'
        ).count()
        monthly_data.append({'month': month, 'total': m_total, 'fraud': m_fraud})

    # Policy type distribution
    policy_stats = {}
    for pt in ['Auto', 'Health', 'Property', 'Life', 'Travel']:
        policy_stats[pt] = {
            'total': Claim.query.filter_by(policy_type=pt).count(),
            'fraud': Claim.query.filter_by(policy_type=pt, fraud_prediction='Fraudulent').count()
        }

    # Risk level distribution
    risk_stats = {
        'Low':      Claim.query.filter_by(risk_level='Low').count(),
        'Medium':   Claim.query.filter_by(risk_level='Medium').count(),
        'High':     Claim.query.filter_by(risk_level='High').count(),
        'Critical': Claim.query.filter_by(risk_level='Critical').count(),
    }

    recent_claims = Claim.query.order_by(Claim.created_at.desc()).limit(5).all()
    fraud_rate    = round((fraud_claims / total_claims * 100), 1) if total_claims else 0

    # Model metrics
    model_info = {}
    if model_artifacts:
        model_info = {
            'name':    model_artifacts.get('model_name', 'N/A'),
            'metrics': model_artifacts.get('metrics', {})
        }

    return render_template('dashboard.html',
        total_claims=total_claims, fraud_claims=fraud_claims,
        legit_claims=legit_claims, pending_claims=pending_claims,
        under_inv=under_inv, monthly_data=json.dumps(monthly_data),
        policy_stats=json.dumps(policy_stats), risk_stats=json.dumps(risk_stats),
        recent_claims=recent_claims, fraud_rate=fraud_rate, model_info=model_info
    )


# ─────────────────────────────────────────────
# ROUTES - CLAIM SUBMISSION
# ─────────────────────────────────────────────
@app.route('/submit-claim', methods=['GET', 'POST'])
@login_required
def submit_claim():
    if request.method == 'POST':
        f = request.form

        # ML prediction
        result = predict_fraud({
            'claim_amount':        f.get('claim_amount'),
            'previous_claims':     f.get('previous_claims', 0),
            'age':                 f.get('age', 35),
            'vehicle_age':         f.get('vehicle_age', 0),
            'witnesses':           f.get('witnesses', 0),
            'incident_severity':   f.get('incident_severity', 'Minor'),
            'authorities_contacted': f.get('authorities_contacted') == 'on',
            'months_as_customer':  f.get('months_as_customer', 24),
            'policy_annual_premium': f.get('policy_annual_premium', 900),
            'umbrella_limit':      f.get('umbrella_limit', 0),
            'capital_gains':       f.get('capital_gains', 0),
            'capital_loss':        f.get('capital_loss', 0),
            'policy_type':         f.get('policy_type'),
            'gender':              f.get('gender'),
            'marital_status':      f.get('marital_status'),
        })

        claim = Claim(
            claim_id              = generate_claim_id(),
            policy_holder_name    = f.get('policy_holder_name'),
            policy_holder_email   = f.get('policy_holder_email'),
            policy_holder_phone   = f.get('policy_holder_phone'),
            claim_amount          = float(f.get('claim_amount', 0)),
            claim_date            = datetime.strptime(f.get('claim_date'), '%Y-%m-%d').date(),
            policy_type           = f.get('policy_type'),
            accident_description  = f.get('accident_description'),
            location              = f.get('location'),
            previous_claims       = int(f.get('previous_claims', 0)),
            age                   = int(f.get('age', 35)),
            gender                = f.get('gender'),
            marital_status        = f.get('marital_status'),
            vehicle_age           = int(f.get('vehicle_age', 0)),
            incident_severity     = f.get('incident_severity', 'Minor'),
            authorities_contacted = f.get('authorities_contacted') == 'on',
            witnesses             = int(f.get('witnesses', 0)),
            fraud_prediction      = result['prediction'],
            fraud_probability     = result['probability'],
            risk_level            = result['risk_level'],
            status                = 'Under Investigation' if result['prediction'] == 'Fraudulent' else 'Pending',
            submitted_by          = current_user.id
        )
        db.session.add(claim)
        db.session.commit()

        flash(f'Claim {claim.claim_id} submitted. Prediction: {result["prediction"]} '
              f'(Fraud Probability: {result["probability"]*100:.1f}%)', 
              'danger' if result['prediction'] == 'Fraudulent' else 'success')
        return redirect(url_for('claim_detail', claim_id=claim.id))

    return render_template('submit_claim.html')


# ─────────────────────────────────────────────
# ROUTES - CLAIM MANAGEMENT
# ─────────────────────────────────────────────
@app.route('/claims')
@login_required
def claims():
    page    = request.args.get('page', 1, type=int)
    status  = request.args.get('status', '')
    pred    = request.args.get('prediction', '')
    risk    = request.args.get('risk', '')
    search  = request.args.get('search', '')
    per_page = 15

    q = Claim.query
    if status:  q = q.filter_by(status=status)
    if pred:    q = q.filter_by(fraud_prediction=pred)
    if risk:    q = q.filter_by(risk_level=risk)
    if search:
        q = q.filter(
            db.or_(
                Claim.claim_id.ilike(f'%{search}%'),
                Claim.policy_holder_name.ilike(f'%{search}%')
            )
        )

    pagination = q.order_by(Claim.created_at.desc()).paginate(
        page=page, per_page=per_page, error_out=False
    )
    return render_template('claims.html', pagination=pagination,
                           status=status, prediction=pred, risk=risk, search=search)


@app.route('/claims/<int:claim_id>')
@login_required
def claim_detail(claim_id):
    claim = Claim.query.get_or_404(claim_id)
    reviewer = User.query.get(claim.reviewed_by) if claim.reviewed_by else None
    submitter = User.query.get(claim.submitted_by) if claim.submitted_by else None
    return render_template('claim_detail.html', claim=claim,
                           reviewer=reviewer, submitter=submitter)


@app.route('/claims/<int:claim_id>/update', methods=['POST'])
@login_required
def update_claim(claim_id):
    claim  = Claim.query.get_or_404(claim_id)
    new_status = request.form.get('status')
    notes      = request.form.get('notes', '')
    if new_status in ['Pending', 'Under Investigation', 'Approved', 'Rejected']:
        claim.status      = new_status
        claim.notes       = notes
        claim.reviewed_by = current_user.id
        claim.reviewed_at = datetime.utcnow()
        db.session.commit()
        flash(f'Claim {claim.claim_id} status updated to {new_status}.', 'success')
    return redirect(url_for('claim_detail', claim_id=claim_id))


# ─────────────────────────────────────────────
# ROUTES - REPORTS
# ─────────────────────────────────────────────
@app.route('/reports')
@login_required
def reports():
    total  = Claim.query.count()
    fraud  = Claim.query.filter_by(fraud_prediction='Fraudulent').count()
    legit  = Claim.query.filter_by(fraud_prediction='Legitimate').count()
    approved = Claim.query.filter_by(status='Approved').count()
    rejected = Claim.query.filter_by(status='Rejected').count()
    under_inv= Claim.query.filter_by(status='Under Investigation').count()
    return render_template('reports.html', total=total, fraud=fraud, legit=legit,
                           approved=approved, rejected=rejected, under_inv=under_inv)


@app.route('/reports/export/csv')
@login_required
def export_csv():
    claims = Claim.query.all()
    si = io.StringIO()
    writer = csv.writer(si)
    writer.writerow([
        'Claim ID', 'Policy Holder', 'Email', 'Phone', 'Amount', 'Date',
        'Policy Type', 'Location', 'Previous Claims', 'Age', 'Gender',
        'Incident Severity', 'Prediction', 'Fraud Probability', 'Risk Level',
        'Status', 'Submitted At'
    ])
    for c in claims:
        writer.writerow([
            c.claim_id, c.policy_holder_name, c.policy_holder_email,
            c.policy_holder_phone, float(c.claim_amount or 0),
            c.claim_date, c.policy_type, c.location, c.previous_claims,
            c.age, c.gender, c.incident_severity, c.fraud_prediction,
            float(c.fraud_probability or 0), c.risk_level, c.status,
            c.created_at
        ])
    output = make_response(si.getvalue())
    output.headers['Content-Disposition'] = 'attachment; filename=fraud_claims_report.csv'
    output.headers['Content-type'] = 'text/csv'
    return output


@app.route('/reports/export/pdf')
@login_required
def export_pdf():
    try:
        from reportlab.lib.pagesizes import A4, landscape
        from reportlab.lib import colors
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.platypus import (SimpleDocTemplate, Table, TableStyle,
                                        Paragraph, Spacer)
        from reportlab.lib.units import cm

        buffer = io.BytesIO()
        doc    = SimpleDocTemplate(buffer, pagesize=landscape(A4))
        styles = getSampleStyleSheet()
        elems  = []

        title_style = ParagraphStyle('Title', parent=styles['Heading1'],
                                     fontSize=18, spaceAfter=12, textColor=colors.HexColor('#1a237e'))
        elems.append(Paragraph('Insurance Fraud Detection Report', title_style))
        elems.append(Paragraph(f'Generated: {datetime.now().strftime("%Y-%m-%d %H:%M")}', styles['Normal']))
        elems.append(Spacer(1, 0.5*cm))

        # Summary stats
        total  = Claim.query.count()
        fraud  = Claim.query.filter_by(fraud_prediction='Fraudulent').count()
        legit  = Claim.query.filter_by(fraud_prediction='Legitimate').count()

        summary_data = [
            ['Metric', 'Count'],
            ['Total Claims', str(total)],
            ['Fraudulent',   str(fraud)],
            ['Legitimate',   str(legit)],
            ['Fraud Rate',   f'{(fraud/total*100):.1f}%' if total else '0%'],
        ]
        tbl = Table(summary_data, colWidths=[6*cm, 4*cm])
        tbl.setStyle(TableStyle([
            ('BACKGROUND',  (0,0), (-1,0), colors.HexColor('#1a237e')),
            ('TEXTCOLOR',   (0,0), (-1,0), colors.white),
            ('FONTNAME',    (0,0), (-1,0), 'Helvetica-Bold'),
            ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#e8eaf6')]),
            ('GRID',        (0,0), (-1,-1), 0.5, colors.grey),
        ]))
        elems.append(tbl)
        elems.append(Spacer(1, 0.5*cm))

        # Claims table
        claims = Claim.query.order_by(Claim.created_at.desc()).limit(50).all()
        table_data = [['Claim ID', 'Policy Holder', 'Amount', 'Type', 'Prediction', 'Risk', 'Status']]
        for c in claims:
            table_data.append([
                c.claim_id, c.policy_holder_name,
                f'${float(c.claim_amount or 0):,.2f}',
                c.policy_type, c.fraud_prediction,
                c.risk_level, c.status
            ])

        tbl2 = Table(table_data, colWidths=[3*cm, 5*cm, 3*cm, 2.5*cm, 3*cm, 2.5*cm, 3*cm])
        tbl2.setStyle(TableStyle([
            ('BACKGROUND',  (0,0), (-1,0), colors.HexColor('#283593')),
            ('TEXTCOLOR',   (0,0), (-1,0), colors.white),
            ('FONTNAME',    (0,0), (-1,0), 'Helvetica-Bold'),
            ('FONTSIZE',    (0,0), (-1,-1), 8),
            ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#e8eaf6')]),
            ('GRID',        (0,0), (-1,-1), 0.3, colors.lightgrey),
        ]))
        elems.append(tbl2)

        doc.build(elems)
        buffer.seek(0)
        return send_file(buffer, mimetype='application/pdf',
                         download_name='fraud_report.pdf', as_attachment=True)
    except ImportError:
        flash('PDF export requires reportlab. Install it with: pip install reportlab', 'warning')
        return redirect(url_for('reports'))


# ─────────────────────────────────────────────
# ROUTES - API (AJAX endpoints)
# ─────────────────────────────────────────────
@app.route('/api/predict', methods=['POST'])
@login_required
def api_predict():
    data   = request.get_json()
    result = predict_fraud(data)
    return jsonify(result)


@app.route('/api/stats')
@login_required
def api_stats():
    total = Claim.query.count()
    fraud = Claim.query.filter_by(fraud_prediction='Fraudulent').count()
    return jsonify({
        'total': total, 'fraud': fraud,
        'legit': total - fraud,
        'fraud_rate': round(fraud / total * 100, 2) if total else 0
    })


# ─────────────────────────────────────────────
# INIT DB
# ─────────────────────────────────────────────
def init_db():
    with app.app_context():
        db.create_all()
        # Create default admin if not exists
        if not User.query.filter_by(username='admin').first():
            admin = User(username='admin', email='admin@example.com',
                         full_name='Administrator', role='admin')
            admin.set_password('Admin@123')
            db.session.add(admin)
            db.session.commit()
            print("✓ Default admin created: admin / Admin@123")


if __name__ == '__main__':
    init_db()
    app.run(debug=True, host='0.0.0.0', port=5000)
