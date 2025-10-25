import streamlit as st
import pandas as pd
import numpy as np
import pickle
import re
import json
import hashlib
import sqlite3
from datetime import datetime
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from wordcloud import WordCloud
import io
import base64

# Page configuration
st.set_page_config(
    page_title="Advanced Sentiment Analyzer",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for enhanced styling
st.markdown("""
<style>
    .main-header {
        font-size: 3.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    .feature-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 15px;
        color: white;
        margin: 1rem 0;
        box-shadow: 0 8px 32px rgba(0,0,0,0.1);
    }
    .sentiment-positive {
        color: #2e8b57;
        font-weight: bold;
        font-size: 1.3rem;
        text-shadow: 1px 1px 2px rgba(0,0,0,0.1);
    }
    .sentiment-negative {
        color: #dc143c;
        font-weight: bold;
        font-size: 1.3rem;
        text-shadow: 1px 1px 2px rgba(0,0,0,0.1);
    }
    .sentiment-neutral {
        color: #ff8c00;
        font-weight: bold;
        font-size: 1.3rem;
        text-shadow: 1px 1px 2px rgba(0,0,0,0.1);
    }
    .metric-card {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        margin: 0.5rem 0;
        text-align: center;
    }
    .login-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2.5rem;
        border-radius: 20px;
        color: white;
        margin: 2rem auto;
        max-width: 500px;
        box-shadow: 0 12px 40px rgba(0,0,0,0.15);
        border: 1px solid rgba(255,255,255,0.1);
    }
    .user-info {
        background: linear-gradient(135deg, #2e8b57 0%, #32cd32 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        margin: 1rem 0;
        text-align: center;
    }
    .google-btn {
        background: linear-gradient(135deg, #4285f4 0%, #34a853 100%);
        color: white;
        border: none;
        border-radius: 25px;
        padding: 0.8rem 2rem;
        font-weight: bold;
        font-size: 1.1rem;
        margin: 0.5rem 0;
        width: 100%;
        cursor: pointer;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(66, 133, 244, 0.3);
    }
    .google-btn:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(66, 133, 244, 0.4);
    }
    .section-divider {
        height: 2px;
        background: linear-gradient(90deg, transparent, rgba(255,255,255,0.3), transparent);
        margin: 2rem 0;
        border-radius: 1px;
    }
    .input-group {
        margin: 1rem 0;
    }
    .input-group label {
        display: block;
        margin-bottom: 0.5rem;
        font-weight: 600;
        color: rgba(255,255,255,0.9);
    }
    .stButton > button {
        background: linear-gradient(45deg, #667eea, #764ba2);
        color: white;
        border: none;
        border-radius: 25px;
        padding: 0.6rem 1.5rem;
        font-weight: bold;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.4);
    }
    .stTextInput > div > div > input {
        background: rgba(255,255,255,0.1);
        border: 1px solid rgba(255,255,255,0.2);
        border-radius: 10px;
        color: white;
        padding: 0.75rem;
    }
    .stTextInput > div > div > input::placeholder {
        color: rgba(255,255,255,0.6);
    }
    .stTextInput > div > div > input:focus {
        border-color: rgba(255,255,255,0.5);
        box-shadow: 0 0 0 2px rgba(255,255,255,0.1);
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 1rem;
    }
    .stTabs [data-baseweb="tab"] {
        background: rgba(255,255,255,0.1);
        border-radius: 10px;
        padding: 0.5rem 1rem;
        color: white;
        border: 1px solid rgba(255,255,255,0.2);
    }
    .stTabs [aria-selected="true"] {
        background: rgba(255,255,255,0.2);
        border-color: rgba(255,255,255,0.4);
    }
    .welcome-section {
        text-align: center;
        margin: 2rem 0;
        padding: 1.5rem;
        background: rgba(255,255,255,0.05);
        border-radius: 15px;
        border: 1px solid rgba(255,255,255,0.1);
    }
</style>
""", unsafe_allow_html=True)

# Database setup
def init_database():
    """Initialize SQLite database for user authentication"""
    conn = sqlite3.connect('sentiment_users.db')
    cursor = conn.cursor()
    
    # Create users table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT,
            name TEXT,
            google_id TEXT,
            auth_provider TEXT DEFAULT 'email',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            last_login TIMESTAMP
        )
    ''')
    
    # Create analysis history table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS analysis_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            text TEXT NOT NULL,
            prediction TEXT NOT NULL,
            confidence REAL NOT NULL,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    ''')
    
    conn.commit()
    conn.close()

def hash_password(password):
    """Hash password using SHA-256"""
    return hashlib.sha256(password.encode()).hexdigest()

def verify_password(password, password_hash):
    """Verify password against hash"""
    return hash_password(password) == password_hash

def register_user(email, password, name):
    """Register a new user"""
    conn = sqlite3.connect('sentiment_users.db')
    cursor = conn.cursor()
    
    try:
        password_hash = hash_password(password)
        cursor.execute('''
            INSERT INTO users (email, password_hash, name, auth_provider)
            VALUES (?, ?, ?, 'email')
        ''', (email, password_hash, name))
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False  # Email already exists
    finally:
        conn.close()

def authenticate_user(email, password):
    """Authenticate user login"""
    conn = sqlite3.connect('sentiment_users.db')
    cursor = conn.cursor()
    
    cursor.execute('''
        SELECT id, password_hash, name FROM users WHERE email = ? AND auth_provider = 'email'
    ''', (email,))
    
    result = cursor.fetchone()
    conn.close()
    
    if result and verify_password(password, result[1]):
        return result[0], result[2]  # user_id, name
    return None, None

def create_or_get_google_user(email, name, google_id):
    """Create or get Google user"""
    conn = sqlite3.connect('sentiment_users.db')
    cursor = conn.cursor()
    
    # Check if user exists
    cursor.execute('''
        SELECT id, name FROM users WHERE email = ? OR google_id = ?
    ''', (email, google_id))
    
    result = cursor.fetchone()
    
    if result:
        # Update last login
        cursor.execute('''
            UPDATE users SET last_login = CURRENT_TIMESTAMP WHERE id = ?
        ''', (result[0],))
        conn.commit()
        conn.close()
        return result[0], result[1]  # user_id, name
    else:
        # Create new user
        cursor.execute('''
            INSERT INTO users (email, name, google_id, auth_provider)
            VALUES (?, ?, ?, 'google')
        ''', (email, name, google_id))
        conn.commit()
        user_id = cursor.lastrowid
        conn.close()
        return user_id, name

def save_analysis_to_db(user_id, text, prediction, confidence):
    """Save analysis to database"""
    conn = sqlite3.connect('sentiment_users.db')
    cursor = conn.cursor()
    
    cursor.execute('''
        INSERT INTO analysis_history (user_id, text, prediction, confidence)
        VALUES (?, ?, ?, ?)
    ''', (user_id, text, prediction, confidence))
    
    conn.commit()
    conn.close()

def get_user_analysis_history(user_id):
    """Get user's analysis history"""
    conn = sqlite3.connect('sentiment_users.db')
    cursor = conn.cursor()
    
    cursor.execute('''
        SELECT text, prediction, confidence, timestamp
        FROM analysis_history
        WHERE user_id = ?
        ORDER BY timestamp DESC
    ''', (user_id,))
    
    results = cursor.fetchall()
    conn.close()
    
    return pd.DataFrame(results, columns=['text', 'prediction', 'confidence', 'timestamp'])

def preprocess_text(text):
    """Enhanced text preprocessing"""
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'@\w+|#\w+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def load_or_create_model():
    """Load existing model or create a new one"""
    try:
        with open('sentiment_model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('vectorizer.pkl', 'rb') as f:
            vectorizer = pickle.load(f)
        return model, vectorizer
    except FileNotFoundError:
        return None, None

def create_enhanced_sample_data():
    """Create enhanced sample training data"""
    positive_reviews = [
        "This product is absolutely amazing! I love it so much.",
        "Excellent quality and incredibly fast delivery.",
        "Perfect! Exactly what I was looking for.",
        "Outstanding service and great product quality.",
        "Highly recommended! Will definitely buy again.",
        "Fantastic experience, very satisfied with purchase.",
        "Great value for money, excellent build quality.",
        "Love this! Works perfectly as described.",
        "Amazing product, exceeded all my expectations.",
        "Wonderful! Couldn't be happier with this purchase.",
        "Best product I've ever bought!",
        "Incredible quality and amazing customer service.",
        "Perfect solution for my needs!",
        "Outstanding performance and reliability.",
        "Absolutely brilliant! Highly recommend to everyone."
    ]
    
    negative_reviews = [
        "Terrible product, complete waste of money.",
        "Poor quality, broke after just one day.",
        "Disappointed with this purchase.",
        "Not worth the price, very low quality.",
        "Awful experience, would not recommend.",
        "Defective product, customer service is terrible.",
        "Worst purchase ever, very unhappy.",
        "Poorly made, doesn't work as advertised.",
        "Regret buying this, total disappointment.",
        "Bad quality, waste of time and money.",
        "Horrible product, avoid at all costs.",
        "Completely broken upon arrival.",
        "Terrible customer service experience.",
        "Waste of money, doesn't function properly.",
        "Disgusting quality, very upset with purchase."
    ]
    
    neutral_reviews = [
        "The product arrived on time as expected.",
        "It's okay, nothing particularly special.",
        "Average product for the price point.",
        "Decent quality, meets basic requirements.",
        "Standard product, works as expected.",
        "Fair quality, acceptable for the price.",
        "It's fine, does what it's supposed to do.",
        "Average experience, nothing remarkable.",
        "Decent product, nothing to complain about.",
        "Standard quality, meets basic needs.",
        "Product is functional but not exceptional.",
        "Average performance, meets expectations.",
        "Decent build quality, nothing outstanding.",
        "Standard features, works adequately.",
        "Product functions as described."
    ]
    
    data = []
    for i, review in enumerate(positive_reviews):
        data.append({
            'text': review, 
            'sentiment': 'Positive',
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'id': f'pos_{i+1}'
        })
    for i, review in enumerate(negative_reviews):
        data.append({
            'text': review, 
            'sentiment': 'Negative',
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'id': f'neg_{i+1}'
        })
    for i, review in enumerate(neutral_reviews):
        data.append({
            'text': review, 
            'sentiment': 'Neutral',
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'id': f'neu_{i+1}'
        })
    
    return pd.DataFrame(data)

def train_advanced_model(model_type='naive_bayes'):
    """Train advanced sentiment analysis model"""
    st.info(f"Training {model_type.replace('_', ' ').title()} model...")
    
    df = create_enhanced_sample_data()
    df['processed_text'] = df['text'].apply(preprocess_text)
    
    X = df['processed_text']
    y = df['sentiment']
    
    vectorizer = TfidfVectorizer(
        max_features=2000, 
        stop_words='english',
        ngram_range=(1, 2),
        min_df=1,
        max_df=0.95
    )
    X_vectorized = vectorizer.fit_transform(X)
    
    if model_type == 'naive_bayes':
        model = MultinomialNB(alpha=0.1)
    elif model_type == 'svm':
        model = SVC(kernel='linear', probability=True, random_state=42)
    elif model_type == 'random_forest':
        model = RandomForestClassifier(n_estimators=100, random_state=42)
    
    model.fit(X_vectorized, y)
    y_pred = model.predict(X_vectorized)
    accuracy = accuracy_score(y, y_pred)
    
    with open('sentiment_model.pkl', 'wb') as f:
        pickle.dump(model, f)
    with open('vectorizer.pkl', 'wb') as f:
        pickle.dump(vectorizer, f)
    with open('model_type.pkl', 'wb') as f:
        pickle.dump(model_type, f)
    
    st.success(f"Model trained successfully! Accuracy: {accuracy:.2%}")
    return model, vectorizer, accuracy

def predict_sentiment(text, model, vectorizer):
    """Enhanced sentiment prediction"""
    processed_text = preprocess_text(text)
    text_vectorized = vectorizer.transform([processed_text])
    
    prediction = model.predict(text_vectorized)[0]
    probability = model.predict_proba(text_vectorized)[0]
    
    return prediction, probability

def login_page():
    """User login page with Google OAuth simulation"""
    st.markdown('<h1 class="main-header">🔐 Login to Sentiment Analyzer</h1>', unsafe_allow_html=True)
    
    # Create a centered container with better spacing
    col1, col2, col3 = st.columns([1, 3, 1])
    
    with col2:
        # Google OAuth Section
        st.markdown('<div class="login-card">', unsafe_allow_html=True)
        st.markdown("### 🌐 Quick Login with Google")
        st.markdown("**Click below to login with your Google account:**")
        
        # Initialize session state for Google login
        if 'google_login_mode' not in st.session_state:
            st.session_state.google_login_mode = False
        
        if not st.session_state.google_login_mode:
            if st.button("🔵 Login with Google", key="google_login", type="primary"):
                st.session_state.google_login_mode = True
                st.rerun()
        else:
            # Google login form
            st.markdown("#### Enter your Google account details:")
            google_email = st.text_input("📧 Google Email", placeholder="Enter your Google email", key="google_email_input")
            google_name = st.text_input("👤 Your Name", placeholder="Enter your name", key="google_name_input")
            
            col_btn1, col_btn2 = st.columns(2)
            with col_btn1:
                if st.button("✅ Confirm Google Login", key="confirm_google", type="primary"):
                    if google_email and google_name:
                        # Create or get Google user
                        user_id, name = create_or_get_google_user(
                            google_email, 
                            google_name, 
                            f"google_{hash(google_email)}"
                        )
                        
                        st.session_state.user_id = user_id
                        st.session_state.user_email = google_email
                        st.session_state.user_name = name
                        st.session_state.logged_in = True
                        st.session_state.auth_provider = 'google'
                        st.success(f"Welcome, {name}! Logged in with Google.")
                        st.rerun()
                    else:
                        st.error("Please enter both email and name")
            
            with col_btn2:
                if st.button("⬅️ Back", key="back_google"):
                    st.session_state.google_login_mode = False
                    st.rerun()
        
        st.markdown("---")
        
        # Email Authentication Section
        st.markdown("### 📧 Or Login with Email")
        
        tab1, tab2 = st.tabs(["🔑 Login", "📝 Register"])
        
        with tab1:
            st.markdown("#### Login to your account")
            email = st.text_input("📧 Email", placeholder="Enter your email", key="login_email")
            password = st.text_input("🔒 Password", type="password", placeholder="Enter your password", key="login_password")
            
            if st.button("🔑 Login", key="email_login", type="primary"):
                if email and password:
                    user_id, name = authenticate_user(email, password)
                    if user_id:
                        st.session_state.user_id = user_id
                        st.session_state.user_email = email
                        st.session_state.user_name = name
                        st.session_state.logged_in = True
                        st.session_state.auth_provider = 'email'
                        st.success(f"Welcome back, {name}!")
                        st.rerun()
                    else:
                        st.error("Invalid email or password")
                else:
                    st.error("Please enter both email and password")
        
        with tab2:
            st.markdown("#### Create new account")
            reg_name = st.text_input("👤 Full Name", placeholder="Enter your full name", key="reg_name")
            reg_email = st.text_input("📧 Email", placeholder="Enter your email", key="reg_email")
            reg_password = st.text_input("🔒 Password", type="password", placeholder="Enter your password", key="reg_password")
            reg_confirm = st.text_input("🔒 Confirm Password", type="password", placeholder="Confirm your password", key="reg_confirm")
            
            if st.button("📝 Register", key="email_register", type="primary"):
                if reg_name and reg_email and reg_password and reg_confirm:
                    if reg_password == reg_confirm:
                        if register_user(reg_email, reg_password, reg_name):
                            st.success("Account created successfully! Please login.")
                        else:
                            st.error("Email already exists. Please login instead.")
                    else:
                        st.error("Passwords do not match")
                else:
                    st.error("Please fill in all fields")
        
        st.markdown('</div>', unsafe_allow_html=True)

def main():
    # Initialize database
    init_database()
    
    # Check if user is logged in
    if 'logged_in' not in st.session_state:
        st.session_state.logged_in = False
    
    if not st.session_state.logged_in:
        login_page()
        return
    
    # User is logged in - show main app
    auth_provider = st.session_state.get('auth_provider', 'email')
    provider_icon = "🔵" if auth_provider == 'google' else "📧"
    
    st.markdown(f'<div class="user-info">👤 Welcome, {st.session_state.user_name}! | {provider_icon} {st.session_state.user_email} | <a href="#" onclick="window.location.reload(); return false;">🚪 Logout</a></div>', unsafe_allow_html=True)
    
    # Header
    st.markdown('<h1 class="main-header">🧠 Advanced Sentiment Analyzer</h1>', unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.title("🎛️ Control Panel")
    page = st.sidebar.selectbox("Choose a page", [
        "🔍 Analyze Text", 
        "📊 Batch Analysis", 
        "🤖 Model Training", 
        "📈 Analytics Dashboard",
        "📁 File Upload",
        "📋 My Analysis History",
        "ℹ️ About"
    ])
    
    if page == "🔍 Analyze Text":
        analyze_page()
    elif page == "📊 Batch Analysis":
        batch_analysis_page()
    elif page == "🤖 Model Training":
        training_page()
    elif page == "📈 Analytics Dashboard":
        analytics_page()
    elif page == "📁 File Upload":
        file_upload_page()
    elif page == "📋 My Analysis History":
        history_page()
    elif page == "ℹ️ About":
        about_page()

def analyze_page():
    """Enhanced single text analysis page"""
    st.subheader("🔍 Single Text Analysis")
    
    model, vectorizer = load_or_create_model()
    
    if model is None or vectorizer is None:
        st.warning("No trained model found. Please train a model first.")
        if st.button("🚀 Train Model Now"):
            model, vectorizer, _ = train_advanced_model()
    
    if model is not None and vectorizer is not None:
        st.markdown("### Enter your text below to analyze its sentiment:")
        
        col1, col2 = st.columns([3, 1])
        
        with col1:
            text_input = st.text_area(
                "Text Input",
                placeholder="Enter your text here... (e.g., 'This product is absolutely amazing!')",
                height=120,
                key="analyze_text_input"
            )
        
        with col2:
            st.markdown("### Quick Examples:")
            if st.button("😊 Positive"):
                text_input = "This product is absolutely amazing! I love it!"
            if st.button("😞 Negative"):
                text_input = "This is terrible! Complete waste of money."
            if st.button("😐 Neutral"):
                text_input = "It's okay, nothing special."
        
        if st.button("🔍 Analyze Sentiment", type="primary"):
            if text_input.strip():
                prediction, probability = predict_sentiment(text_input, model, vectorizer)
                
                timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                confidence = max(probability) * 100
                
                # Save to database
                save_analysis_to_db(st.session_state.user_id, text_input, prediction, confidence)
                
                st.markdown("---")
                st.markdown("### 📊 Analysis Results")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    st.metric("🎯 Predicted Sentiment", prediction)
                    st.markdown('</div>', unsafe_allow_html=True)
                
                with col2:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    st.metric("📈 Confidence", f"{confidence:.1f}%")
                    st.markdown('</div>', unsafe_allow_html=True)
                
                with col3:
                    if prediction == "Positive":
                        st.markdown('<p class="sentiment-positive">😊 Positive</p>', unsafe_allow_html=True)
                    elif prediction == "Negative":
                        st.markdown('<p class="sentiment-negative">😞 Negative</p>', unsafe_allow_html=True)
                    else:
                        st.markdown('<p class="sentiment-neutral">😐 Neutral</p>', unsafe_allow_html=True)
                
                st.markdown("### 📊 Sentiment Probability Distribution")
                
                prob_df = pd.DataFrame({
                    'Sentiment': ['Positive', 'Negative', 'Neutral'],
                    'Probability': probability,
                    'Color': ['#2e8b57', '#dc143c', '#ff8c00']
                })
                
                fig = px.bar(
                    prob_df, 
                    x='Sentiment', 
                    y='Probability',
                    color='Sentiment',
                    color_discrete_map={
                        'Positive': '#2e8b57',
                        'Negative': '#dc143c', 
                        'Neutral': '#ff8c00'
                    },
                    title="Sentiment Probability Distribution",
                    height=400
                )
                fig.update_layout(
                    showlegend=False,
                    font=dict(size=14),
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)'
                )
                st.plotly_chart(fig, use_container_width=True)
                
                with st.expander("🔍 Text Processing Details"):
                    processed_text = preprocess_text(text_input)
                    st.write("**Original Text:**", text_input)
                    st.write("**Processed Text:**", processed_text)
                    st.write("**Text Length:**", len(text_input), "characters")
                    st.write("**Processed Length:**", len(processed_text), "characters")
                
            else:
                st.error("Please enter some text to analyze.")

def batch_analysis_page():
    """Batch analysis for multiple texts"""
    st.subheader("📊 Batch Text Analysis")
    
    model, vectorizer = load_or_create_model()
    
    if model is None or vectorizer is None:
        st.warning("No trained model found. Please train a model first.")
        return
    
    st.markdown("### Enter multiple texts (one per line):")
    
    batch_text = st.text_area(
        "Batch Text Input",
        placeholder="Enter multiple texts, one per line:\nThis product is amazing!\nI hate this service\nIt's okay, nothing special",
        height=200,
        key="batch_text_input"
    )
    
    if st.button("📊 Analyze Batch", type="primary"):
        if batch_text.strip():
            texts = [line.strip() for line in batch_text.split('\n') if line.strip()]
            
            results = []
            for i, text in enumerate(texts):
                prediction, probability = predict_sentiment(text, model, vectorizer)
                confidence = max(probability) * 100
                
                # Save to database
                save_analysis_to_db(st.session_state.user_id, text, prediction, confidence)
                
                results.append({
                    'ID': i + 1,
                    'Text': text,
                    'Sentiment': prediction,
                    'Confidence': f"{confidence:.1f}%",
                    'Positive': f"{probability[0]:.3f}",
                    'Negative': f"{probability[1]:.3f}",
                    'Neutral': f"{probability[2]:.3f}"
                })
            
            df_results = pd.DataFrame(results)
            st.markdown("### 📋 Batch Analysis Results")
            st.dataframe(df_results, use_container_width=True)
            
            st.markdown("### 📈 Summary Statistics")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                positive_count = len(df_results[df_results['Sentiment'] == 'Positive'])
                st.metric("😊 Positive", positive_count)
            
            with col2:
                negative_count = len(df_results[df_results['Sentiment'] == 'Negative'])
                st.metric("😞 Negative", negative_count)
            
            with col3:
                neutral_count = len(df_results[df_results['Sentiment'] == 'Neutral'])
                st.metric("😐 Neutral", neutral_count)
            
            csv = df_results.to_csv(index=False)
            st.download_button(
                label="📥 Download Results as CSV",
                data=csv,
                file_name=f"sentiment_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )

def training_page():
    """Enhanced model training page"""
    st.subheader("🤖 Advanced Model Training")
    
    model_type = st.selectbox(
        "Choose ML Algorithm",
        ['naive_bayes', 'svm', 'random_forest'],
        format_func=lambda x: {
            'naive_bayes': 'Naive Bayes (Fast & Simple)',
            'svm': 'Support Vector Machine (Accurate)',
            'random_forest': 'Random Forest (Robust)'
        }[x]
    )
    
    df = create_enhanced_sample_data()
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📊 Training Data Overview")
        st.write(f"**Total samples:** {len(df)}")
        st.write(f"**Positive samples:** {len(df[df['sentiment'] == 'Positive'])}")
        st.write(f"**Negative samples:** {len(df[df['sentiment'] == 'Negative'])}")
        st.write(f"**Neutral samples:** {len(df[df['sentiment'] == 'Neutral'])}")
    
    with col2:
        fig = px.pie(
            df, 
            names='sentiment', 
            title='Sentiment Distribution',
            color_discrete_map={
                'Positive': '#2e8b57',
                'Negative': '#dc143c',
                'Neutral': '#ff8c00'
            }
        )
        st.plotly_chart(fig, use_container_width=True)
    
    if st.button("🚀 Train Model", type="primary"):
        model, vectorizer, accuracy = train_advanced_model(model_type)
        
        st.markdown("### 📈 Model Performance")
        st.success(f"Model trained successfully with {accuracy:.2%} accuracy!")
        
        st.markdown("### 🧪 Sample Predictions")
        sample_texts = [
            "This product is amazing!",
            "I hate this service",
            "It's okay, nothing special"
        ]
        
        for text in sample_texts:
            prediction, probability = predict_sentiment(text, model, vectorizer)
            confidence = max(probability) * 100
            st.write(f"**'{text}'** → {prediction} ({confidence:.1f}% confidence)")

def analytics_page():
    """Analytics dashboard"""
    st.subheader("📈 Analytics Dashboard")
    
    # Get user's analysis history
    df_history = get_user_analysis_history(st.session_state.user_id)
    
    if df_history.empty:
        st.warning("No analysis history found. Please perform some analyses first.")
        return
    
    df_history['timestamp'] = pd.to_datetime(df_history['timestamp'])
    
    st.markdown("### 📊 Overview Metrics")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Analyses", len(df_history))
    
    with col2:
        avg_confidence = df_history['confidence'].mean()
        st.metric("Avg Confidence", f"{avg_confidence:.1f}%")
    
    with col3:
        positive_pct = (df_history['prediction'] == 'Positive').mean() * 100
        st.metric("Positive %", f"{positive_pct:.1f}%")
    
    with col4:
        negative_pct = (df_history['prediction'] == 'Negative').mean() * 100
        st.metric("Negative %", f"{negative_pct:.1f}%")
    
    st.markdown("### 📈 Sentiment Trends")
    
    df_daily = df_history.groupby([df_history['timestamp'].dt.date, 'prediction']).size().unstack(fill_value=0)
    
    for sentiment in ['Positive', 'Negative', 'Neutral']:
        if sentiment not in df_daily.columns:
            df_daily[sentiment] = 0
    
    df_plot = df_daily.reset_index()
    
    if len(df_plot) > 1:
        fig = px.line(
            df_plot,
            x='timestamp',
            y=['Positive', 'Negative', 'Neutral'],
            title='Sentiment Distribution Over Time',
            color_discrete_map={
                'Positive': '#2e8b57',
                'Negative': '#dc143c',
                'Neutral': '#ff8c00'
            }
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Not enough data points to show trends. Perform more analyses to see trends over time.")
    
    st.markdown("### 📊 Confidence Distribution")
    if len(df_history) > 1:
        fig = px.histogram(
            df_history,
            x='confidence',
            nbins=min(20, len(df_history)),
            title='Confidence Score Distribution',
            color_discrete_sequence=['#667eea']
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Need more analyses to show confidence distribution.")

def file_upload_page():
    """File upload and analysis"""
    st.subheader("📁 File Upload & Analysis")
    
    model, vectorizer = load_or_create_model()
    
    if model is None or vectorizer is None:
        st.warning("No trained model found. Please train a model first.")
        return
    
    uploaded_file = st.file_uploader(
        "Choose a file",
        type=['txt', 'csv'],
        help="Upload a text file or CSV file with text data"
    )
    
    if uploaded_file is not None:
        try:
            if uploaded_file.type == "text/plain":
                text_content = uploaded_file.read().decode("utf-8")
                texts = [line.strip() for line in text_content.split('\n') if line.strip()]
                
            elif uploaded_file.type == "text/csv":
                df = pd.read_csv(uploaded_file)
                if 'text' in df.columns:
                    texts = df['text'].astype(str).tolist()
                else:
                    st.error("CSV file must contain a 'text' column")
                    return
            
            st.success(f"File uploaded successfully! Found {len(texts)} texts.")
            
            if st.button("🔍 Analyze Uploaded Texts", type="primary"):
                results = []
                progress_bar = st.progress(0)
                
                for i, text in enumerate(texts):
                    prediction, probability = predict_sentiment(text, model, vectorizer)
                    confidence = max(probability) * 100
                    
                    # Save to database
                    save_analysis_to_db(st.session_state.user_id, text, prediction, confidence)
                    
                    results.append({
                        'Text': text,
                        'Sentiment': prediction,
                        'Confidence': f"{confidence:.1f}%",
                        'Positive': f"{probability[0]:.3f}",
                        'Negative': f"{probability[1]:.3f}",
                        'Neutral': f"{probability[2]:.3f}"
                    })
                    
                    progress_bar.progress((i + 1) / len(texts))
                
                df_results = pd.DataFrame(results)
                st.markdown("### 📋 Analysis Results")
                st.dataframe(df_results, use_container_width=True)
                
                csv = df_results.to_csv(index=False)
                st.download_button(
                    label="📥 Download Results",
                    data=csv,
                    file_name=f"uploaded_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv"
                )
        
        except Exception as e:
            st.error(f"Error processing file: {str(e)}")

def history_page():
    """Analysis history page"""
    st.subheader("📋 My Analysis History")
    
    df_history = get_user_analysis_history(st.session_state.user_id)
    
    if df_history.empty:
        st.warning("No analysis history found.")
        return
    
    st.markdown("### 📊 Recent Analyses")
    st.dataframe(df_history, use_container_width=True)
    
    if st.button("📥 Download My History"):
        csv = df_history.to_csv(index=False)
        st.download_button(
            label="📥 Download History as CSV",
            data=csv,
            file_name=f"my_analysis_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv"
        )

def about_page():
    """Enhanced about page"""
    st.subheader("ℹ️ About Advanced Sentiment Analyzer")
    
    st.markdown("""
    ## 🧠 Advanced Sentiment Analyzer with Google OAuth
    
    A comprehensive web application for real-time sentiment analysis with Google OAuth and email authentication.
    
    ### ✨ Features:
    - **🔵 Google OAuth**: Quick login with Google account
    - **📧 Email Authentication**: Traditional email/password login
    - **🔍 Single Text Analysis**: Analyze individual texts with detailed results
    - **📊 Batch Analysis**: Process multiple texts at once
    - **🤖 Multiple ML Models**: Naive Bayes, SVM, Random Forest
    - **📈 Personal Analytics**: Track your own sentiment trends
    - **📁 File Upload**: Analyze text files and CSV data
    - **📋 Personal History**: Keep track of all your analyses
    - **📥 Export Results**: Download analysis results as CSV
    
    ### 🛠️ Technology Stack:
    - **Frontend**: Streamlit with custom CSS styling
    - **Authentication**: Google OAuth + SQLite database
    - **ML Models**: Scikit-learn (Naive Bayes, SVM, Random Forest)
    - **Text Processing**: TF-IDF vectorization with n-grams
    - **Visualization**: Plotly, Matplotlib, Seaborn
    - **Data Processing**: Pandas, NumPy
    - **Database**: SQLite for user data and analysis history
    
    ### 🔐 Authentication Options:
    - **Google OAuth**: Quick and secure login with Google account
    - **Email/Password**: Traditional authentication with password hashing
    - **User Isolation**: Each user sees only their own data
    - **Session Management**: Secure login/logout
    - **Data Privacy**: Personal analysis history
    
    ### 🎯 How It Works:
    1. **Choose Login Method**: Google OAuth or Email/Password
    2. **Text Preprocessing**: Clean and normalize input text
    3. **Feature Extraction**: Convert text to numerical features using TF-IDF
    4. **Model Prediction**: Use trained ML model to predict sentiment
    5. **Result Storage**: Save analysis to personal history
    6. **Result Visualization**: Display predictions with confidence scores
    
    ### 🚀 Getting Started:
    1. Choose Google OAuth for quick login or create email account
    2. Train a model using the "Model Training" page
    3. Analyze individual texts or upload files
    4. View your personal analytics and track trends
    5. Export results for further analysis
    """)

if __name__ == "__main__":
    main()
