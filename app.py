import csv
from pathlib import Path
from nltk.stem import PorterStemmer
from nltk.tokenize import RegexpTokenizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

stemmer = PorterStemmer()
tokenizer = RegexpTokenizer(r"[a-z]+")


def tokens(text):
    return [stemmer.stem(word) for word in tokenizer.tokenize(text.lower()) if len(word) > 1]


def train():
    with Path(__file__).with_name("emails.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    model = make_pipeline(TfidfVectorizer(tokenizer=tokens, token_pattern=None),
                          LogisticRegression(C=3, random_state=42))
    return model.fit([row["text"] for row in rows], [row["label"] for row in rows])


def classify(model, text):
    if not model[0].transform([text]).nnz:
        return "Unknown"
    return {"spam": "Likely spam", "ham": "Likely legitimate"}[model.predict([text])[0]]


if __name__ == "__main__":
    import streamlit as st
    st.title("Email spam detection")
    st.caption("Demo trained on 40 synthetic emails. Use sample text and keep private information out.")
    message = st.text_area("Email subject and body", height=180)
    if st.button("Classify email"):
        model = st.cache_resource(train)()
        st.subheader(classify(model, message))
        st.caption("Unknown means no recognized words. A legitimate prediction does not establish safety.")
