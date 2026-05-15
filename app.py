import streamlit as st
import joblib

# Load the brain (the model pipeline we just trained)
try:
    model = joblib.load('sentiment_model.pkl')
except:
    st.error("Model file not found. Please run train.py first!")

# UI Setup
st.set_page_config(page_title="Sentiment Analyzer", page_icon="🧠")
st.title("📊 Real-Time Sentiment Analysis")
st.markdown("Enter a tweet or sentence below to see if the sentiment is **Positive** or **Negative**.")

# User Input
user_text = st.text_area("Analyze Text:", placeholder="Type something here...")

if st.button("Predict"):
    if user_text.strip() != "":
        # Predict
        prediction = model.predict([user_text])[0]
        
        # Sentiment 140 labels: 0 = Negative, 4 = Positive
        result = "Positive" if prediction == 4 else "Negative"
        
        # Styling the output
        if result == "Positive":
            st.success(f"Result: {result} 😊")
        else:
            st.error(f"Result: {result} ☹️")
    else:
        st.warning("Please enter some text to analyze.")