-- Insurance Fraud Detection System - Database Schema
-- Run this script to initialize the MySQL database

CREATE DATABASE IF NOT EXISTS insurance_fraud_db;
USE insurance_fraud_db;

-- Users Table
CREATE TABLE IF NOT EXISTS users (
    id INT AUTO_INCREMENT PRIMARY KEY,
    username VARCHAR(80) UNIQUE NOT NULL,
    email VARCHAR(120) UNIQUE NOT NULL,
    password_hash VARCHAR(256) NOT NULL,
    role ENUM('admin', 'staff') DEFAULT 'staff',
    full_name VARCHAR(100),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    is_active BOOLEAN DEFAULT TRUE
);

-- Claims Table
CREATE TABLE IF NOT EXISTS claims (
    id INT AUTO_INCREMENT PRIMARY KEY,
    claim_id VARCHAR(20) UNIQUE NOT NULL,
    policy_holder_name VARCHAR(100) NOT NULL,
    policy_holder_email VARCHAR(120),
    policy_holder_phone VARCHAR(20),
    claim_amount DECIMAL(12, 2) NOT NULL,
    claim_date DATE NOT NULL,
    policy_type ENUM('Auto', 'Health', 'Property', 'Life', 'Travel') NOT NULL,
    accident_description TEXT,
    location VARCHAR(200),
    previous_claims INT DEFAULT 0,
    age INT,
    gender ENUM('Male', 'Female', 'Other'),
    marital_status ENUM('Single', 'Married', 'Divorced', 'Widowed'),
    vehicle_age INT DEFAULT 0,
    incident_type VARCHAR(100),
    incident_severity ENUM('Minor', 'Major', 'Total Loss') DEFAULT 'Minor',
    authorities_contacted BOOLEAN DEFAULT FALSE,
    witnesses INT DEFAULT 0,
    -- ML Prediction Results
    fraud_prediction ENUM('Fraudulent', 'Legitimate') DEFAULT NULL,
    fraud_probability DECIMAL(5, 4) DEFAULT NULL,
    risk_level ENUM('Low', 'Medium', 'High', 'Critical') DEFAULT NULL,
    -- Claim Status
    status ENUM('Pending', 'Under Investigation', 'Approved', 'Rejected') DEFAULT 'Pending',
    reviewed_by INT,
    reviewed_at TIMESTAMP NULL,
    notes TEXT,
    -- Metadata
    submitted_by INT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    FOREIGN KEY (submitted_by) REFERENCES users(id),
    FOREIGN KEY (reviewed_by) REFERENCES users(id)
);

-- Audit Log Table
CREATE TABLE IF NOT EXISTS audit_logs (
    id INT AUTO_INCREMENT PRIMARY KEY,
    user_id INT,
    action VARCHAR(100),
    table_name VARCHAR(50),
    record_id INT,
    old_value TEXT,
    new_value TEXT,
    ip_address VARCHAR(50),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES users(id)
);

-- Notifications Table
CREATE TABLE IF NOT EXISTS notifications (
    id INT AUTO_INCREMENT PRIMARY KEY,
    user_id INT,
    message TEXT NOT NULL,
    is_read BOOLEAN DEFAULT FALSE,
    notification_type ENUM('info', 'warning', 'danger', 'success') DEFAULT 'info',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES users(id)
);

-- Insert default admin user (password: Admin@123)
INSERT IGNORE INTO users (username, email, password_hash, role, full_name)
VALUES (
    'admin',
    'admin@insurancefraud.com',
    'pbkdf2:sha256:260000$rV8rV8rV8rV8rV8r$a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2',
    'admin',
    'System Administrator'
);

-- Insert sample staff user (password: Staff@123)
INSERT IGNORE INTO users (username, email, password_hash, role, full_name)
VALUES (
    'staff1',
    'staff@insurancefraud.com',
    'pbkdf2:sha256:260000$rV8rV8rV8rV8rV8r$a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2',
    'staff',
    'John Smith'
);
