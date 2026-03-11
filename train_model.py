"""
Insurance Fraud Detection - ML Model Training Script
Run this script FIRST to train and save the fraud detection model.
Usage: python train_model.py
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             classification_report)
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# 1. GENERATE SYNTHETIC TRAINING DATA
# ─────────────────────────────────────────────
np.random.seed(42)

def generate_fraud_dataset(n_samples=10000):
    """Generate a realistic synthetic insurance fraud dataset."""
    
    n_fraud = int(n_samples * 0.20)   # 20% fraudulent
    n_legit = n_samples - n_fraud

    def gen_records(n, is_fraud):
        data = {}
        if is_fraud:
            data['claim_amount']         = np.random.exponential(15000, n) + 5000
            data['previous_claims']      = np.random.poisson(3.5, n)
            data['age']                  = np.random.randint(20, 45, n)
            data['vehicle_age']          = np.random.randint(8, 25, n)
            data['witnesses']            = np.random.randint(0, 2, n)
            data['incident_severity']    = np.random.choice([1, 2, 3], n, p=[0.1, 0.3, 0.6])
            data['authorities_contacted']= np.random.choice([0, 1], n, p=[0.6, 0.4])
            data['months_as_customer']   = np.random.randint(1, 24, n)
            data['policy_annual_premium']= np.random.normal(1200, 300, n)
            data['umbrella_limit']       = np.random.choice([0, 1000000, 2000000], n, p=[0.7, 0.2, 0.1])
            data['capital_gains']        = np.random.randint(0, 5000, n)
            data['capital_loss']         = np.random.randint(0, 70000, n)
            data['injury_claim']         = np.random.exponential(8000, n)
            data['property_claim']       = np.random.exponential(10000, n)
            data['vehicle_claim']        = np.random.exponential(12000, n)
        else:
            data['claim_amount']         = np.random.exponential(6000, n) + 500
            data['previous_claims']      = np.random.poisson(0.8, n)
            data['age']                  = np.random.randint(25, 75, n)
            data['vehicle_age']          = np.random.randint(0, 15, n)
            data['witnesses']            = np.random.randint(0, 4, n)
            data['incident_severity']    = np.random.choice([1, 2, 3], n, p=[0.5, 0.35, 0.15])
            data['authorities_contacted']= np.random.choice([0, 1], n, p=[0.3, 0.7])
            data['months_as_customer']   = np.random.randint(12, 120, n)
            data['policy_annual_premium']= np.random.normal(900, 200, n)
            data['umbrella_limit']       = np.random.choice([0, 1000000, 2000000], n, p=[0.4, 0.35, 0.25])
            data['capital_gains']        = np.random.randint(0, 50000, n)
            data['capital_loss']         = np.random.randint(0, 30000, n)
            data['injury_claim']         = np.random.exponential(3000, n)
            data['property_claim']       = np.random.exponential(4000, n)
            data['vehicle_claim']        = np.random.exponential(5000, n)

        policy_types   = ['Auto', 'Health', 'Property', 'Life', 'Travel']
        genders        = ['Male', 'Female']
        marital_status = ['Single', 'Married', 'Divorced', 'Widowed']

        data['policy_type']    = np.random.choice(policy_types, n)
        data['gender']         = np.random.choice(genders, n)
        data['marital_status'] = np.random.choice(marital_status, n)
        data['fraud']          = int(is_fraud)
        return pd.DataFrame(data)

    df_fraud = gen_records(n_fraud, True)
    df_legit = gen_records(n_legit, False)
    df = pd.concat([df_fraud, df_legit], ignore_index=True).sample(frac=1, random_state=42)
    return df


# ─────────────────────────────────────────────
# 2. PREPROCESSING
# ─────────────────────────────────────────────
def preprocess_data(df):
    le = LabelEncoder()
    cat_cols = ['policy_type', 'gender', 'marital_status']
    for col in cat_cols:
        df[col] = le.fit_transform(df[col].astype(str))
    df['claim_amount']          = np.clip(df['claim_amount'], 0, 200000)
    df['previous_claims']       = np.clip(df['previous_claims'], 0, 20)
    df['policy_annual_premium'] = np.clip(df['policy_annual_premium'], 0, 10000)
    return df


# ─────────────────────────────────────────────
# 3. TRAIN MODELS
# ─────────────────────────────────────────────
def train_models(X_train, X_test, y_train, y_test):
    results = {}

    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, C=0.1, random_state=42),
        'Decision Tree':       DecisionTreeClassifier(max_depth=8, min_samples_split=20, random_state=42),
        'Random Forest':       RandomForestClassifier(n_estimators=100, max_depth=12,
                                                       min_samples_split=10, random_state=42, n_jobs=-1),
        'Gradient Boosting':   GradientBoostingClassifier(n_estimators=100, learning_rate=0.1,
                                                           max_depth=5, random_state=42),
    }

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    best_model = None
    best_auc   = 0

    print("\n" + "="*60)
    print("  MODEL TRAINING RESULTS")
    print("="*60)

    for name, model in models.items():
        if name == 'Logistic Regression':
            model.fit(X_train_scaled, y_train)
            y_pred      = model.predict(X_test_scaled)
            y_prob      = model.predict_proba(X_test_scaled)[:, 1]
        else:
            model.fit(X_train, y_train)
            y_pred      = model.predict(X_test)
            y_prob      = model.predict_proba(X_test)[:, 1]

        acc  = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec  = recall_score(y_test, y_pred)
        f1   = f1_score(y_test, y_pred)
        auc  = roc_auc_score(y_test, y_prob)

        results[name] = {'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1, 'auc': auc}

        print(f"\n{name}:")
        print(f"  Accuracy : {acc:.4f}")
        print(f"  Precision: {prec:.4f}")
        print(f"  Recall   : {rec:.4f}")
        print(f"  F1 Score : {f1:.4f}")
        print(f"  ROC-AUC  : {auc:.4f}")

        if auc > best_auc:
            best_auc   = auc
            best_model = (name, model, scaler if name == 'Logistic Regression' else None)

    return results, best_model


# ─────────────────────────────────────────────
# 4. FEATURE IMPORTANCE
# ─────────────────────────────────────────────
def get_feature_importance(model, feature_names):
    if hasattr(model, 'feature_importances_'):
        importance = pd.DataFrame({
            'feature':    feature_names,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        print("\nTop 10 Important Features:")
        print(importance.head(10).to_string(index=False))
        return importance
    return None


# ─────────────────────────────────────────────
# 5. MAIN
# ─────────────────────────────────────────────
if __name__ == '__main__':
    print("Insurance Fraud Detection - Model Training")
    print("=" * 60)

    # Generate data
    print("\n[1/5] Generating synthetic dataset...")
    df = generate_fraud_dataset(10000)
    print(f"      Dataset shape: {df.shape}")
    print(f"      Fraud rate   : {df['fraud'].mean():.2%}")

    # Preprocess
    print("\n[2/5] Preprocessing data...")
    df = preprocess_data(df)

    feature_cols = [
        'claim_amount', 'previous_claims', 'age', 'vehicle_age',
        'witnesses', 'incident_severity', 'authorities_contacted',
        'months_as_customer', 'policy_annual_premium', 'umbrella_limit',
        'capital_gains', 'capital_loss', 'injury_claim', 'property_claim',
        'vehicle_claim', 'policy_type', 'gender', 'marital_status'
    ]

    X = df[feature_cols]
    y = df['fraud']

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Handle class imbalance with SMOTE
    print("\n[3/5] Applying SMOTE for class balancing...")
    sm = SMOTE(random_state=42)
    X_train_res, y_train_res = sm.fit_resample(X_train, y_train)
    print(f"      After SMOTE - Fraud: {y_train_res.sum()}, Legit: {(y_train_res==0).sum()}")

    # Train models
    print("\n[4/5] Training models...")
    results, best_model_tuple = train_models(X_train_res, X_test, y_train_res, y_test)

    best_name, best_clf, best_scaler = best_model_tuple
    print(f"\n✓ Best model: {best_name} (AUC = {results[best_name]['auc']:.4f})")

    # Feature importance
    get_feature_importance(best_clf, feature_cols)

    # Save artifacts
    print("\n[5/5] Saving model artifacts...")
    os.makedirs('models', exist_ok=True)

    model_artifacts = {
        'model':           best_clf,
        'scaler':          best_scaler,
        'feature_cols':    feature_cols,
        'model_name':      best_name,
        'metrics':         results[best_name],
        'all_metrics':     results,
        'label_encoders':  {},
    }
    joblib.dump(model_artifacts, 'models/fraud_model.pkl')

    # Save performance summary
    perf = pd.DataFrame(results).T
    perf.to_csv('models/model_performance.csv')

    print("      ✓ models/fraud_model.pkl saved")
    print("      ✓ models/model_performance.csv saved")
    print("\n" + "="*60)
    print("  TRAINING COMPLETE - Ready to start the Flask app!")
    print("="*60)
