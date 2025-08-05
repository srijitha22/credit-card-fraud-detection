from flask import Flask, render_template, request, redirect, url_for, session, flash,make_response
import pickle
import re
import sqlite3
from werkzeug.security import generate_password_hash, check_password_hash
import smtplib
import os
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import pandas as pd
from custom_transformers import AmountTransformer
from fpdf import FPDF
from datetime import datetime, timedelta 
from functools import wraps
from json import JSONEncoder
import numpy as np

app = Flask(__name__)
app.secret_key = 'your_secret_key_here'  # Should be a long random string
app.config['SESSION_TYPE'] = 'filesystem'  # Or 'redis' for production
app.config['PERMANENT_SESSION_LIFETIME'] = timedelta(days=1)  # Session duration

# Database setup
def init_db():
    conn = sqlite3.connect('users.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS users
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                 email TEXT UNIQUE NOT NULL,
                 password TEXT NOT NULL)''')
    conn.commit()
    conn.close()

init_db()

#Load the pipleine
def load_pipeline():
    try:
        with open('fraud_detection_pipeline.pkl', 'rb') as f:
            return pickle.load(f)
    except Exception as e:
        print(f"Error loading pipeline: {e}")
        # You might want to regenerate the pipeline here
        raise

pipeline = load_pipeline()

# Input validation
def validate_input(text):
    if re.search(r'[^a-zA-Z0-9, ]', text):
        return False
    if len(text.split()) <= 2:
        return False
    return True


# Custom JSON encoder to handle numpy types
class CustomJSONEncoder(JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.int64, np.int32, np.float64)):
            return float(obj) if isinstance(obj, np.float64) else int(obj)
        return super().default(obj)

# Set the custom encoder
app.json_provider_class = CustomJSONEncoder

# Add this decorator for login-required routes
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user' not in session:
            flash('Please log in to access this page', 'danger')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

# Initialize prediction history in session
@app.before_request
def before_request():
    if 'prediction_history' not in session:
        session['prediction_history'] = []

# Routes
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']
        
        conn = sqlite3.connect('users.db')
        c = conn.cursor()
        c.execute("SELECT * FROM users WHERE email = ?", (email,))
        user = c.fetchone()
        conn.close()
        
        if user and check_password_hash(user[2], password):
            session['user'] = email
            flash('Login successful!', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid email or password', 'danger')
    
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']
        confirm_password = request.form['confirm_password']
        
        if password != confirm_password:
            flash('Passwords do not match', 'danger')
        elif len(password) < 6:
            flash('Password must be at least 6 characters', 'danger')
        else:
            hashed_password = generate_password_hash(password)
            try:
                conn = sqlite3.connect('users.db')
                c = conn.cursor()
                c.execute("INSERT INTO users (email, password) VALUES (?, ?)", 
                         (email, hashed_password))
                conn.commit()
                conn.close()
                flash('Registration successful! Please login', 'success')
                return redirect(url_for('login'))
            except sqlite3.IntegrityError:
                flash('Email already registered', 'danger')
    
    return render_template('register.html')


@app.route('/dashboard', methods=['GET', 'POST'])
@login_required
def dashboard():
    description = ""
    amount = ""
    prediction = None
    
    if request.method == 'POST':
        description = request.form.get('description', '').strip()
        amount = request.form.get('amount', '').strip()
        
        if description and amount:
            if validate_input(description):
                try:
                    # Make prediction
                    input_data = pd.DataFrame({
                        'Description': [description],
                        'Amount': [float(amount)]
                    })
                    prediction = int(pipeline.predict(input_data)[0])
                    
                    # Create history entry
                    history_entry = {
                        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        'description': description,
                        'amount': amount,
                        'prediction': prediction
                    }
                    
                    # Initialize history if not exists
                    if 'prediction_history' not in session:
                        session['prediction_history'] = []
                    
                    # Add to history (limit to 50 entries)
                    session['prediction_history'].append(history_entry)
                    session['prediction_history'] = session['prediction_history'][-50:]
                    session.modified = True
                    
                except Exception as e:
                    flash(f'Prediction error: {str(e)}', 'danger')
    
    return render_template('dashboard.html',
                         prediction=prediction,
                         user_email=session['user'],
                         description=description,
                         amount=amount,
                         history=session.get('prediction_history', []))

# Add PDF download route
@app.route('/download-history')
@login_required
def download_history():
    try:
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Arial", size=12)
        
        # Header
        pdf.cell(200, 10, txt="Fraud Detection Prediction History", ln=1, align='C')
        pdf.cell(200, 10, txt=f"User: {session['user']}", ln=1, align='C')
        pdf.cell(200, 10, txt=f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=1, align='C')
        pdf.ln(10)
        
        # Get history
        history = session.get('prediction_history', [])
        
        if not history:
            pdf.cell(200, 10, txt="No prediction history available", ln=1, align='C')
        else:
            for idx, item in enumerate(history, 1):
                # Set color based on prediction
                if item['prediction'] == 1:
                    pdf.set_fill_color(255, 200, 200)  # Light red
                else:
                    pdf.set_fill_color(200, 255, 200)  # Light green
                
                # Add entry
                pdf.cell(200, 10, txt=f"Prediction #{idx}", ln=1, fill=True)
                pdf.cell(200, 10, txt=f"Date: {item['timestamp']}", ln=1)
                pdf.cell(200, 10, txt=f"Description: {item['description']}", ln=1)
                pdf.cell(200, 10, txt=f"Amount: Rs. {item['amount']}", ln=1)
                pdf.cell(200, 10, txt=f"Result: {'FRAUDULENT' if item['prediction'] == 1 else 'NORMAL'}", ln=1)
                pdf.ln(5)
        
        # Generate PDF
        response = make_response(pdf.output(dest='S').encode('latin-1','replace'))
        response.headers['Content-Type'] = 'application/pdf'
        response.headers['Content-Disposition'] = 'attachment; filename=prediction_history.pdf'
        return response
        
    except Exception as e:
        flash(f'Failed to generate PDF: {str(e)}', 'danger')
        return redirect(url_for('dashboard'))

# Add clear history route
@app.route('/clear-history')
@login_required
def clear_history():
    session['prediction_history'] = []
    session.modified = True
    flash('Prediction history cleared successfully!', 'success')
    return redirect(url_for('dashboard'))


@app.route('/about')
def about():
    return render_template('about.html')

app.config['MAIL_SERVER'] = 'smtp.gmail.com'  # Using Gmail as example
app.config['MAIL_PORT'] = 587
app.config['MAIL_USE_TLS'] = True
app.config['MAIL_USERNAME'] = 'harishadusumalli1234@gmail.com'  # Your email
app.config['MAIL_PASSWORD'] = 'nqku flfa wauf ebqt'  # Use App Password for Gmail
app.config['MAIL_DEFAULT_SENDER'] = 'harishadusumalli1234@gmail.com'

# Add this new route for handling contact form submissions
@app.route('/contact', methods=['GET', 'POST'])
def contact():
    if request.method == 'POST':
        name = request.form['name']
        email = request.form['email']
        message = request.form['message']
        
        # Send email
        try:
            msg = MIMEMultipart()
            msg['From'] = app.config['MAIL_DEFAULT_SENDER']
            msg['To'] = app.config['MAIL_DEFAULT_SENDER']  # Sending to yourself
            msg['Subject'] = f"New Contact Form Submission from {name}"
            
            body = f"""
            You have received a new message from your Fraud Detection System contact form.
            
            Name: {name}
            Email: {email}
            
            Message:
            {message}
            """
            
            msg.attach(MIMEText(body, 'plain'))
            
            with smtplib.SMTP(app.config['MAIL_SERVER'], app.config['MAIL_PORT']) as server:
                server.starttls()
                server.login(app.config['MAIL_USERNAME'], app.config['MAIL_PASSWORD'])
                server.send_message(msg)
            
            flash('Your message has been sent successfully!', 'success')
            return redirect(url_for('contact'))
        except Exception as e:
            flash(f'Failed to send message. Error: {str(e)}', 'danger')
    
    return render_template('contact.html')

@app.route('/logout')
def logout():
    session.pop('user', None)
    flash('You have been logged out', 'info')
    return redirect(url_for('index'))

if __name__ == '__main__':
    app.run(debug=True)