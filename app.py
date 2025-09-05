import streamlit as st
import PyPDF2
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -------------------------
# Helper: Extract text from PDF
# -------------------------
def extract_text_from_pdf(file):
    reader = PyPDF2.PdfReader(file)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text
    return text


# -------------------------
# Streamlit Page Config
# -------------------------
st.set_page_config(
    page_title="Resume–JD Matcher",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -------------------------
# Custom CSS for Styling
# -------------------------
st.markdown(
    """
    <style>
        body {
            background-color: #f9f9f9;
        }
        .main-title {
            font-size:36px !important;
            color:#2E86C1;
            text-align:center;
            font-weight:bold;
        }
        .sub-header {
            color:#117864;
            font-size:20px !important;
            margin-top:20px;
        }
        .result-table {
            border-radius: 10px;
            border: 2px solid #D6DBDF;
            padding: 10px;
        }
    </style>
    """,
    unsafe_allow_html=True
)

# -------------------------
# Title
# -------------------------
st.markdown("<h1 class='main-title'>📄 Resume – Job Description Matching App</h1>", unsafe_allow_html=True)
st.write("Upload a Job Description and multiple Resumes (PDF/TXT) to see how well they match.")

# -------------------------
# Upload Job Description
# -------------------------
st.markdown("<p class='sub-header'>📌 Upload Job Description</p>", unsafe_allow_html=True)
jd_file = st.file_uploader("Upload Job Description (PDF/TXT)", type=["pdf", "txt"])

job_desc = ""
if jd_file is not None:
    if jd_file.type == "application/pdf":
        job_desc = extract_text_from_pdf(jd_file)
    else:
        job_desc = jd_file.read().decode("utf-8")

    with st.expander("📖 Extracted Job Description"):
        st.write(job_desc if len(job_desc) < 1500 else job_desc[:1500] + " ...")


# -------------------------
# Upload Resumes
# -------------------------
st.markdown("<p class='sub-header'>📌 Upload Resumes</p>", unsafe_allow_html=True)
resumes = st.file_uploader("Upload Resumes (PDF/TXT)", type=["pdf", "txt"], accept_multiple_files=True)

resume_texts = []
resume_names = []

if resumes:
    for file in resumes:
        if file.type == "application/pdf":
            text = extract_text_from_pdf(file)
        else:
            text = file.read().decode("utf-8")
        resume_texts.append(text)
        resume_names.append(file.name)

# -------------------------
# Matching Logic + Conditions
# -------------------------
if job_desc and resume_texts:
    vectorizer = TfidfVectorizer(stop_words="english")
    docs = [job_desc] + resume_texts
    tfidf_matrix = vectorizer.fit_transform(docs)

    jd_vec = tfidf_matrix[0]
    resume_vecs = tfidf_matrix[1:]

    scores = cosine_similarity(jd_vec, resume_vecs)[0]

    results = pd.DataFrame({
        "Resume": resume_names,
        "Match Score (%)": (scores * 100).round(2)
    })

    # Apply conditions
    def classify(score):
        if score > 55:
            return "✅ Suitable for the Job"
        elif score > 35:
            return "⚠️ Needs Resume Simplification"
        else:
            return "❌ Rejected – Improve Resume"

    results["Status"] = results["Match Score (%)"].apply(classify)
    results = results.sort_values("Match Score (%)", ascending=False)

    # Display Results
    st.markdown("<p class='sub-header'>📊 Results</p>", unsafe_allow_html=True)
    st.dataframe(results, use_container_width=True)

    # Highlight best resume
    best_resume = results.iloc[0]
    st.success(f"🏆 Best Match: *{best_resume['Resume']}* with a score of *{best_resume['Match Score (%)']}%*")

    # Download option
    st.download_button(
        "⬇️ Download Results",
        results.to_csv(index=False),
        "ranked_resumes.csv",
        "text/csv",
        use_container_width=True
    )