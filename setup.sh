#!/bin/bash
# ══════════════════════════════════════════════════════════════
#  FraudShield - One-Click Setup Script
#  Usage: chmod +x setup.sh && ./setup.sh
# ══════════════════════════════════════════════════════════════

set -e

echo ""
echo "╔══════════════════════════════════════════════════════╗"
echo "║      FraudShield - Insurance Fraud Detection         ║"
echo "║              Auto Setup Script                        ║"
echo "╚══════════════════════════════════════════════════════╝"
echo ""

# 1. Create virtual environment
echo "[1/5] Creating Python virtual environment..."
python3 -m venv venv
source venv/bin/activate

# 2. Install dependencies
echo "[2/5] Installing dependencies..."
pip install -q -r requirements.txt
echo "      ✓ Dependencies installed"

# 3. Create .env file
echo "[3/5] Creating .env configuration..."
cat > .env << 'EOF'
SECRET_KEY=fraudshield-secret-key-2024-change-in-production
DATABASE_URL=mysql+pymysql://root:password@localhost/insurance_fraud_db
FLASK_ENV=development
FLASK_DEBUG=1
EOF
echo "      ✓ .env created - UPDATE DATABASE_URL with your MySQL credentials!"

# 4. Train ML model
echo "[4/5] Training ML model (this may take 1-2 minutes)..."
python train_model.py

# 5. Initialize database
echo "[5/5] Initializing database..."
python -c "
from app import app, init_db
with app.app_context():
    init_db()
    print('      ✓ Database initialized')
"

echo ""
echo "╔══════════════════════════════════════════════════════╗"
echo "║                  SETUP COMPLETE!                     ║"
echo "╠══════════════════════════════════════════════════════╣"
echo "║  Run: python app.py                                  ║"
echo "║  Open: http://localhost:5000                         ║"
echo "║                                                      ║"
echo "║  Login: admin / Admin@123                            ║"
echo "╚══════════════════════════════════════════════════════╝"
echo ""
