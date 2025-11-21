
import os
import streamlit as st
import requests
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification

# ----------------------------
# STREAMLIT CONFIG
# ----------------------------
st.set_page_config(page_title="Fake News Detector (BERT)", page_icon="📰", layout="centered")

st.title("📰 Fake News Detector (BERT)")
st.caption("Model: bert-base-uncased fine-tuned on UKPLab/liar (binary True/False) with Google Fact Check Lookup")

# ----------------------------
# LOAD MODEL (CACHE FOR SPEED)
# ----------------------------
@st.cache_resource
def load_model():
    model_dir = "D:\\Codding\\NLP_FN_proj\\fake_news_model\\best_model"  # path to your saved model
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    pipe = pipeline("text-classification", model=model, tokenizer=tokenizer)
    id2label = model.config.id2label
    return pipe, id2label

pipe, id2label = load_model()

# ----------------------------
# GOOGLE FACT CHECK API CONFIG
# ----------------------------
API_KEY = "AIzaSyAGNkA7BV4utMlVz25EoQVwx_2gJdktdkc"  # <-- Replace with your key from Google Cloud
ENDPOINT = "https://factchecktools.googleapis.com/v1alpha1/claims:search"

def google_fact_check(statement):
    params = {"query": statement, "key": API_KEY, "languageCode": "en"}
    response = requests.get(ENDPOINT, params=params)
    if response.status_code == 200:
        return response.json().get("claims", [])
    else:
        return []

def get_fact_check_summary(claims):
    if not claims:
        return None
    claim = claims[0]
    text = claim.get("text", "No claim text found.")
    if "claimReview" in claim:
        review = claim["claimReview"][0]
        rating = review.get("textualRating", "No rating provided")
        publisher = review.get("publisher", {}).get("name", "Unknown publisher")
        url = review.get("url", "#")
        return f"**Claim:** {text}\n**Rating:** {rating}\n**Publisher:** {publisher}\n", url
    return None

# ----------------------------
# FORM FOR USER INPUT
# ----------------------------
with st.form("detect"):
    txt = st.text_area(
        "Paste a claim, headline, or short article snippet:",
        height=140,
        placeholder="e.g., 'Government confirms aliens landed in 2025...'",
        help="Shorter claims work best on LIAR-style data."
    )
    submitted = st.form_submit_button("Analyze")

# ----------------------------
# PREDICTION & FACT CHECK LOGIC
# ----------------------------
if submitted and txt.strip():
    with st.spinner("Analyzing with BERT model..."):
        out = pipe(txt)[0]
    label = out["label"].lower()  # "true" or "false"
    score = out["score"]

    st.markdown(f"### Prediction: **{label.upper()}**")
    st.progress(float(score))
    st.write(f"Confidence: {score:.2%}")

    if label == "false":
        st.error("This statement is likely FALSE. No fact-check lookup performed.")
    else:
        st.info("Model predicts TRUE. Checking trusted fact-check databases...")
        with st.spinner("Looking up sources..."):
            claims = google_fact_check(txt)
        summary = get_fact_check_summary(claims)

        if summary:
            content, url = summary
            st.success(content)
            st.markdown(f"[Click here to read the full fact check]({url})")
        else:
            st.warning("No verified sources found. This statement may be **misleading or unverifiable**.")

else:
    st.write("Enter some text and click **Analyze**.")
