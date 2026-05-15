import pandas as pd
import joblib
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

print("Loading dataset...")
# Reading with latin-1 encoding because of the special characters in tweets
df = pd.read_csv(r"E:\data\training.1600000.processed.noemoticon.csv", 
                 encoding='latin-1', 
                 names=["target", "ids", "date", "flag", "user", "text"])

# Optional: Use a smaller sample (e.g., 500k) to speed up training on Windows
df = df.sample(n=500000, random_state=42)

def clean_tweet(text):
    text = re.sub(r'@[A-Za-z0-9]+', '', text) # Remove @mentions
    text = re.sub(r'https?://[A-Za-z0-9./]+', '', text) # Remove URLs
    text = re.sub(r'[^a-zA-Z ]', '', text) # Remove special characters
    return text.lower()

print("Cleaning text...")
df['text'] = df['text'].apply(clean_tweet)

# Split data
X_train, X_test, y_train, y_test = train_test_split(df['text'], df['target'], test_size=0.1)

# Build the pipeline
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(max_features=100000, ngram_range=(1,2))),
    ('model', LogisticRegression(max_iter=1000))
])

print("Training... this might take a few minutes.")
pipeline.fit(X_train, y_train)

# Save the model
joblib.dump(pipeline, 'sentiment_model.pkl')
print("Model saved as sentiment_model.pkl!")