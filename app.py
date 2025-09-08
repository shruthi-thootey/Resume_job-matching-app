import streamlit as st
import PyPDF2
import pandas as pd
import joblib 
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

vectorizer = joblib.load("resume_vectorizer.pkl")

model= joblib.load("svm_model.pkl")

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
        /* Background Gradient */
        .stApp {
            background: linear-gradient(135deg, #e3f2fd, #ffffff, #fce4ec);
            background-attachment: fixed;
        }

        /* Main Title */
        .main-title {
            font-size:36px !important;
            color:#1A5276 !important;   /* Darker blue */
            text-align:center;
            font-weight:bold;
            margin-bottom: 20px;
            text-shadow: 1px 1px 2px #ffffff;
        }

        /* Sub-headers */
        .sub-header {
            color:#145A32 !important;   /* Dark green */
            font-size:20px !important;
            margin-top:20px;
            font-weight:bold;
            text-shadow: 0.5px 0.5px 1px #ffffff;
        }

        /* Normal text */
        .stMarkdown, .stText, p {
            color: #2C3E50 !important;  /* Dark grey for readability */
        }

        /* Cards */
        .result-card {
            background: rgba(255,255,255,0.95);
            border-radius: 15px;
            padding: 15px;
            margin: 10px 0;
            box-shadow: 2px 2px 10px rgba(0,0,0,0.1);
            color: #2C3E50 !important;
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
# Sidebar for Uploads
# -------------------------
st.sidebar.header("📂 Upload Files")
jd_file = st.sidebar.file_uploader("Upload Job Description (PDF/TXT)", type=["pdf", "txt"])
resumes = st.sidebar.file_uploader("Upload Resumes (PDF/TXT)", type=["pdf", "txt"], accept_multiple_files=True)

# -------------------------
# Extract Job Description
# -------------------------
job_desc = ""
if jd_file is not None:
    if jd_file.type == "application/pdf":
        job_desc = extract_text_from_pdf(jd_file)
    else:
        job_desc = jd_file.read().decode("utf-8")

    with st.expander("📖 Extracted Job Description"):
        st.write(job_desc if len(job_desc) < 1500 else job_desc[:1500] + " ...")

# -------------------------
# Extract Resumes
# -------------------------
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
# Matching Logic + Display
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

    # -------------------------
    # Display Results
    # -------------------------
    st.markdown("<p class='sub-header'>📊 Results</p>", unsafe_allow_html=True)

    for i, row in results.iterrows():
        st.markdown(
            f"""
            <div class='result-card'>
                <h4>{row['Resume']}</h4>
                <p><b>Match Score:</b> {row['Match Score (%)']}%</p>
                <p><b>Status:</b> {row['Status']}</p>
            </div>
            """,
            unsafe_allow_html=True
        )
        st.progress(int(row["Match Score (%)"]))

    # Highlight best resume
    best_resume = results.iloc[0]
    st.success(f"🏆 Best Match: *{best_resume['Resume']}* with a score of *{best_resume['Match Score (%)']}%*")

    # Bar chart comparison
    st.markdown("### 📈 Resume Match Comparison")
    st.bar_chart(results.set_index("Resume")["Match Score (%)"])

    # Download option
    st.download_button(
        "⬇️ Download Results",
        results.to_csv(index=False),
        "ranked_resumes.csv",
        "text/csv",
        use_container_width=True
    )
