import streamlit as st
import pandas as pd
import numpy as np
import pickle
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import matplotlib.pyplot as plt
import seaborn as sns

# Download required NLTK data with SSL workaround
import ssl
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    try:
        nltk.download('punkt', quiet=True)
    except Exception as e:
        st.warning(f"Could not download punkt tokenizer: {e}")

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    try:
        nltk.download('stopwords', quiet=True)
    except Exception as e:
        st.warning(f"Could not download stopwords: {e}")

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    try:
        nltk.download('wordnet', quiet=True)
    except Exception as e:
        st.warning(f"Could not download wordnet: {e}")

# Page configuration
st.set_page_config(
    page_title="Sentiment Analyzer",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sentiment-positive {
        color: #2e8b57;
        font-weight: bold;
        font-size: 1.2rem;
    }
    .sentiment-negative {
        color: #dc143c;
        font-weight: bold;
        font-size: 1.2rem;
    }
    .sentiment-neutral {
        color: #ff8c00;
        font-weight: bold;
        font-size: 1.2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

def preprocess_text(text):
    """Preprocess text for sentiment analysis"""
    # Convert to lowercase
    text = text.lower()
    
    # Remove special characters and digits
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

def load_or_create_model():
    """Load existing model or create a new one"""
    try:
        # Try to load existing model
        with open('sentiment_model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('vectorizer.pkl', 'rb') as f:
            vectorizer = pickle.load(f)
        return model, vectorizer
    except FileNotFoundError:
        return None, None

def create_sample_data():
    """Create sample training data for demonstration"""
    positive_reviews = [
        "This product is amazing! I love it so much.",
        "Excellent quality and fast delivery.",
        "Perfect! Exactly what I was looking for.",
        "Outstanding service and great product.",
        "Highly recommended! Will buy again.",
        "Fantastic experience, very satisfied.",
        "Great value for money, excellent quality.",
        "Love this! Works perfectly as described.",
        "Amazing product, exceeded my expectations.",
        "Wonderful! Couldn't be happier with this purchase."
    ]
    
    negative_reviews = [
        "Terrible product, complete waste of money.",
        "Poor quality, broke after one day.",
        "Disappointed with this purchase.",
        "Not worth the price, very low quality.",
        "Awful experience, would not recommend.",
        "Defective product, customer service is bad.",
        "Worst purchase ever, very unhappy.",
        "Poorly made, doesn't work as advertised.",
        "Regret buying this, total disappointment.",
        "Bad quality, waste of time and money."
    ]
    
    neutral_reviews = [
        "The product arrived on time.",
        "It's okay, nothing special.",
        "Average product for the price.",
        "Decent quality, meets basic needs.",
        "Standard product, works as expected.",
        "Fair quality, acceptable for the price.",
        "It's fine, does what it's supposed to do.",
        "Average experience, nothing remarkable.",
        "Decent product, nothing to complain about.",
        "Standard quality, meets requirements."
    ]
    
    # Create DataFrame
    data = []
    for review in positive_reviews:
        data.append({'text': review, 'sentiment': 'Positive'})
    for review in negative_reviews:
        data.append({'text': review, 'sentiment': 'Negative'})
    for review in neutral_reviews:
        data.append({'text': review, 'sentiment': 'Neutral'})
    
    return pd.DataFrame(data)

def train_model():
    """Train a sentiment analysis model"""
    st.info("Training sentiment analysis model...")
    
    # Create sample data
    df = create_sample_data()
    
    # Preprocess text
    df['processed_text'] = df['text'].apply(preprocess_text)
    
    # Split data
    X = df['processed_text']
    y = df['sentiment']
    
    # Vectorize text
    vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
    X_vectorized = vectorizer.fit_transform(X)
    
    # Train model
    model = MultinomialNB()
    model.fit(X_vectorized, y)
    
    # Save model and vectorizer
    with open('sentiment_model.pkl', 'wb') as f:
        pickle.dump(model, f)
    with open('vectorizer.pkl', 'wb') as f:
        pickle.dump(vectorizer, f)
    
    st.success("Model trained and saved successfully!")
    return model, vectorizer

def predict_sentiment(text, model, vectorizer):
    """Predict sentiment for given text"""
    # Preprocess text
    processed_text = preprocess_text(text)
    
    # Vectorize
    text_vectorized = vectorizer.transform([processed_text])
    
    # Predict
    prediction = model.predict(text_vectorized)[0]
    probability = model.predict_proba(text_vectorized)[0]
    
    return prediction, probability

def main():
    # Header
    st.markdown('<h1 class="main-header">💬 Real-Time Sentiment Analyzer</h1>', unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox("Choose a page", ["Analyze Text", "Model Training", "About"])
    
    if page == "Analyze Text":
        analyze_page()
    elif page == "Model Training":
        training_page()
    elif page == "About":
        about_page()

def analyze_page():
    """Main sentiment analysis page"""
    st.subheader("Text Sentiment Analysis")
    
    # Load or create model
    model, vectorizer = load_or_create_model()
    
    if model is None or vectorizer is None:
        st.warning("No trained model found. Please train a model first.")
        if st.button("Train Model Now"):
            model, vectorizer = train_model()
    
    if model is not None and vectorizer is not None:
        # Text input
        st.write("Enter your text below to analyze its sentiment:")
        text_input = st.text_area(
            "Text Input",
            placeholder="Enter your text here... (e.g., 'This product is amazing!')",
            height=100
        )
        
        # Analyze button
        if st.button("Analyze Sentiment", type="primary"):
            if text_input.strip():
                # Predict sentiment
                prediction, probability = predict_sentiment(text_input, model, vectorizer)
                
                # Display results
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Predicted Sentiment", prediction)
                
                with col2:
                    confidence = max(probability) * 100
                    st.metric("Confidence", f"{confidence:.1f}%")
                
                with col3:
                    # Color-coded sentiment
                    if prediction == "Positive":
                        st.markdown('<p class="sentiment-positive">😊 Positive</p>', unsafe_allow_html=True)
                    elif prediction == "Negative":
                        st.markdown('<p class="sentiment-negative">😞 Negative</p>', unsafe_allow_html=True)
                    else:
                        st.markdown('<p class="sentiment-neutral">😐 Neutral</p>', unsafe_allow_html=True)
                
                # Probability breakdown
                st.subheader("Sentiment Probabilities")
                prob_df = pd.DataFrame({
                    'Sentiment': ['Positive', 'Negative', 'Neutral'],
                    'Probability': probability
                })
                
                # Create bar chart
                fig, ax = plt.subplots(figsize=(8, 4))
                colors = ['#2e8b57', '#dc143c', '#ff8c00']
                bars = ax.bar(prob_df['Sentiment'], prob_df['Probability'], color=colors)
                ax.set_ylabel('Probability')
                ax.set_title('Sentiment Probability Distribution')
                ax.set_ylim(0, 1)
                
                # Add value labels on bars
                for bar, prob in zip(bars, prob_df['Probability']):
                    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                           f'{prob:.3f}', ha='center', va='bottom')
                
                st.pyplot(fig)
                
            else:
                st.error("Please enter some text to analyze.")

def training_page():
    """Model training page"""
    st.subheader("Model Training")
    
    st.write("This page allows you to train a new sentiment analysis model.")
    
    if st.button("Train New Model", type="primary"):
        model, vectorizer = train_model()
        
        # Show training data info
        df = create_sample_data()
        st.subheader("Training Data Overview")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Dataset Statistics:**")
            st.write(f"Total samples: {len(df)}")
            st.write(f"Positive samples: {len(df[df['sentiment'] == 'Positive'])}")
            st.write(f"Negative samples: {len(df[df['sentiment'] == 'Negative'])}")
            st.write(f"Neutral samples: {len(df[df['sentiment'] == 'Neutral'])}")
        
        with col2:
            # Sentiment distribution chart
            fig, ax = plt.subplots(figsize=(6, 4))
            sentiment_counts = df['sentiment'].value_counts()
            colors = ['#2e8b57', '#dc143c', '#ff8c00']
            ax.pie(sentiment_counts.values, labels=sentiment_counts.index, autopct='%1.1f%%', colors=colors)
            ax.set_title('Sentiment Distribution')
            st.pyplot(fig)
        
        # Show sample data
        st.subheader("Sample Training Data")
        st.dataframe(df.head(10))

def about_page():
    """About page"""
    st.subheader("About This Application")
    
    st.write("""
    ## Real-Time Sentiment Analyzer 💬
    
    This application uses machine learning to analyze the sentiment of text input in real-time.
    
    ### Features:
    - **Real-time Analysis**: Get instant sentiment predictions
    - **Confidence Scores**: See how confident the model is in its predictions
    - **Visual Results**: Color-coded sentiment display and probability charts
    - **Easy to Use**: Simple text input interface
    
    ### Technology Stack:
    - **Frontend**: Streamlit (Python web framework)
    - **ML Model**: Scikit-learn (Naive Bayes classifier)
    - **Text Processing**: NLTK and TF-IDF vectorization
    - **Visualization**: Matplotlib and Seaborn
    
    ### How it Works:
    1. **Text Preprocessing**: Clean and normalize input text
    2. **Feature Extraction**: Convert text to numerical features using TF-IDF
    3. **Prediction**: Use trained Naive Bayes model to predict sentiment
    4. **Results**: Display prediction with confidence scores and visualizations
    
    ### Model Training:
    The model is trained on a sample dataset of labeled reviews with three sentiment categories:
    - **Positive** 😊: Expressing satisfaction, happiness, or approval
    - **Negative** 😞: Expressing dissatisfaction, disappointment, or disapproval  
    - **Neutral** 😐: Expressing neither positive nor negative sentiment
    
    ### Getting Started:
    1. Navigate to the "Analyze Text" page
    2. Enter your text in the input box
    3. Click "Analyze Sentiment" to get instant results
    4. View the sentiment prediction, confidence score, and probability breakdown
    """)

if __name__ == "__main__":
    main()
