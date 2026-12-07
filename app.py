import streamlit as st
import joblib
@st.cache_resource
def load_model():
    model = joblib.load('model.pkl')
    tfidf = joblib.load('tfidf.pkl')
    return model, tfidf
model, tfidf = load_model()
st.title("IT Ticket Classifier")
st.write("Type an IT support ticket and the model will predict its category.")
ticket = st.text_area("Ticket text", height=150)
if st.button("Predict"):
    if ticket.strip() == "":
        st.warning("Please enter some text.")
    else:
        X = tfidf.transform([ticket])
        if X.nnz == 0:     
            st.error("None of these words are known to the model. Please describe the issue in more detail.")
            st.stop()    
        prediction = model.predict(X)[0]
        probs = model.predict_proba(X)[0]          

        confidence = probs.max()
        st.success(f"Predicted category: **{prediction}**  ({confidence:.0%} confident)")

        if confidence < 0.6:
            st.info("The model is not very sure. This ticket may belong to more than one category.")
        import pandas as pd
        prob_df = pd.DataFrame({'Category': model.classes_, 'Probability': probs})
        prob_df = prob_df.sort_values('Probability', ascending=False)
        st.bar_chart(prob_df.set_index('Category'))