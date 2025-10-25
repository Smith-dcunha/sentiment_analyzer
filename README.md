# Real-Time Sentiment Analyzer Web App

A simple web application that analyzes text sentiment in real-time using machine learning.

## Features

- **Real-time Sentiment Analysis**: Get instant predictions for text input
- **Confidence Scores**: See how confident the model is in its predictions
- **Visual Results**: Color-coded sentiment display and probability charts
- **Interactive Interface**: Clean, user-friendly Streamlit interface
- **Model Training**: Built-in model training with sample data

## Technology Stack

- **Frontend**: Streamlit (Python web framework)
- **ML Model**: Scikit-learn (Naive Bayes classifier)
- **Text Processing**: NLTK and TF-IDF vectorization
- **Visualization**: Matplotlib and Seaborn

## Installation

1. Clone or download this project
2. Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Usage

1. Run the Streamlit application:

```bash
streamlit run app.py
```

2. Open your browser and navigate to the URL shown in the terminal (usually `http://localhost:8501`)

3. Use the application:
   - **Analyze Text**: Enter text and get sentiment analysis
   - **Model Training**: Train a new model with sample data
   - **About**: Learn more about the application

## How It Works

1. **Text Preprocessing**: Clean and normalize input text
2. **Feature Extraction**: Convert text to numerical features using TF-IDF
3. **Prediction**: Use trained Naive Bayes model to predict sentiment
4. **Results**: Display prediction with confidence scores and visualizations

## Sentiment Categories

- **Positive** 😊: Expressing satisfaction, happiness, or approval
- **Negative** 😞: Expressing dissatisfaction, disappointment, or disapproval  
- **Neutral** 😐: Expressing neither positive nor negative sentiment

## Project Structure

```
sentiment_analyzer/
├── app.py                 # Main Streamlit application
├── requirements.txt       # Python dependencies
└── README.md             # This file
```

## Future Enhancements

- Integration with real datasets (IMDb, Amazon reviews)
- Support for multiple languages
- Advanced ML models (neural networks, transformers)
- API endpoints for external integration
- User feedback collection for model improvement
