import pandas as pd
import streamlit as st
from nltk.stem import PorterStemmer
from nltk.tokenize import wordpunct_tokenize
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

THRESHOLD = 0.3  # below this score the bot says it doesn't know
stemmer = PorterStemmer()


def preprocess(text):
    """Lowercase, tokenize, remove stop words and punctuation, then stem."""
    tokens = wordpunct_tokenize(text.lower())
    return [stemmer.stem(t) for t in tokens if t.isalnum() and t not in ENGLISH_STOP_WORDS]


@st.cache_resource
def build_model():
    faqs = pd.read_csv("faqs.csv")
    vectorizer = TfidfVectorizer(analyzer=preprocess)
    matrix = vectorizer.fit_transform(faqs["question"])
    return faqs, vectorizer, matrix


def get_answer(question):
    faqs, vectorizer, matrix = build_model()
    scores = cosine_similarity(vectorizer.transform([question]), matrix)[0]
    best = scores.argmax()
    if scores[best] < THRESHOLD:
        return "Sorry, I don't know that. Please ask about admissions, fees, hostel or scholarships."
    return faqs["answer"][best]


st.title("🎓 College Admission FAQ Chatbot")

if "messages" not in st.session_state:
    st.session_state.messages = [("assistant", "Hello! Ask me about admissions.")]

if question := st.chat_input("Type your question"):
    st.session_state.messages += [("user", question), ("assistant", get_answer(question))]

for role, message in st.session_state.messages:
    st.chat_message(role).write(message)
