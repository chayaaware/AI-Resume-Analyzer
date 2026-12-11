
import streamlit as st
import re
import io
import html
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="AI Resume Analyzer",
    page_icon="📄",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #f5f6fc;
}

.block-container {
    max-width: 1150px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

.hero {
    background: linear-gradient(120deg, #35217d, #6651d9, #3984e8);
    padding: 38px;
    border-radius: 22px;
    color: white;
    margin-bottom: 28px;
    box-shadow: 0 10px 30px rgba(70, 60, 160, 0.18);
}

.hero h1 {
    color: white;
    font-size: 36px;
    font-weight: 800;
    margin-bottom: 10px;
}

.hero p {
    color: #e5e7ff;
    font-size: 16px;
}

.section-title {
    color: #252344;
    font-size: 21px;
    font-weight: 700;
    margin: 20px 0 12px 0;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: white;
    border-radius: 16px;
    border: 1px solid #e8e8f2;
}

div.stButton > button {
    background: linear-gradient(100deg, #5844c8, #397ee8);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px 20px;
    font-weight: 700;
    min-height: 48px;
    transition: 0.2s;
}

div.stButton > button:hover {
    color: white;
    border: none;
    transform: translateY(-2px);
    box-shadow: 0 5px 15px #b9b5ec;
}

div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #e7e5f4;
    padding: 18px;
    border-radius: 14px;
}

.skill {
    display: inline-block;
    padding: 8px 13px;
    margin: 5px 5px 5px 0;
    border-radius: 20px;
    font-size: 13px;
    font-weight: 600;
}

.matched {
    color: #13764c;
    background: #e3f8ed;
}

.missing {
    color: #b33a4a;
    background: #fff0f1;
}

.footer {
    text-align: center;
    color: #88889b;
    padding: 25px 0 5px;
    font-size: 13px;
}

div[data-testid="stFileUploader"] {
    background: #f8f8ff;
    border: 1px dashed #aaa0e7;
    border-radius: 12px;
    padding: 12px;
}

</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------

st.markdown("""
<div class="hero">
    <h1>📄 AI Resume Analyzer</h1>
    <p>Smart resume analysis. Better career opportunities.</p>
    <p>Upload your resume and discover how well it matches your dream job.</p>
</div>
""", unsafe_allow_html=True)

# ---------------- SKILLS DATABASE ----------------

skills = [
    "python", "java", "c++", "sql", "html", "css",
    "javascript", "machine learning", "deep learning",
    "data science", "flask", "django", "git",
    "communication", "problem solving", "react"
]

# ---------------- INPUT SECTION ----------------

st.markdown('<div class="section-title">🚀 Start Your Analysis</div>',
            unsafe_allow_html=True)

col1, col2 = st.columns(2, gap="large")

with col1:
    with st.container(border=True):
        st.subheader("📎 Upload Resume")
        st.write("Upload your resume in PDF format.")
        resume = st.file_uploader(
            "Choose your PDF resume",
            type=["pdf"]
        )

        if resume:
            st.success("Resume uploaded successfully!")

with col2:
    with st.container(border=True):
        st.subheader("💼 Job Description")
        st.write("Paste the job description you want to target.")
        job_description = st.text_area(
            "Job description",
            height=190,
            placeholder="Paste the complete job description here..."
        )

st.write("")

analyze = st.button(
    "✨ Analyze My Resume",
    use_container_width=True
)

# ---------------- ANALYSIS ----------------

if analyze:

    if resume is None or not job_description.strip():
        st.warning("Please upload your resume and enter a job description.")

    else:
        try:
            pdf = PdfReader(io.BytesIO(resume.getvalue()))

            resume_text = " ".join(
                page.extract_text() or "" for page in pdf.pages
            )

            if not resume_text.strip():
                st.error(
                    "No readable text found. Please upload a text-based PDF."
                )

            else:
                vectorizer = TfidfVectorizer(stop_words="english")

                vectors = vectorizer.fit_transform([
                    resume_text,
                    job_description
                ])

                score = cosine_similarity(
                    vectors[0:1],
                    vectors[1:2]
                )[0][0] * 100

                resume_lower = resume_text.lower()
                job_lower = job_description.lower()

                resume_skills = [
                    skill for skill in skills
                    if re.search(
                        r"(?<!\w)" + re.escape(skill) + r"(?!\w)",
                        resume_lower
                    )
                ]

                job_skills = [
                    skill for skill in skills
                    if re.search(
                        r"(?<!\w)" + re.escape(skill) + r"(?!\w)",
                        job_lower
                    )
                ]

                matched = [
                    skill for skill in job_skills
                    if skill in resume_skills
                ]

                missing = [
                    skill for skill in job_skills
                    if skill not in resume_skills
                ]

                # ---------------- RESULTS ----------------

                st.markdown("---")

                st.markdown(
                    '<div class="section-title">📊 Resume Analysis Results</div>',
                    unsafe_allow_html=True
                )

                result1, result2, result3 = st.columns(3)

                with result1:
                    st.metric("Text Similarity", f"{score:.1f}%")

                with result2:
                    st.metric("Matched Skills", len(matched))

                with result3:
                    st.metric("Skills to Improve", len(missing))

                st.progress(int(round(score)))

                if score >= 70:
                    st.success("Strong text similarity with the job description!")
                elif score >= 40:
                    st.info("Moderate text similarity. Consider improving your resume.")
                else:
                    st.warning("Low text similarity. Tailor your resume to the job description.")

                st.caption(
                    "Note: This is a TF-IDF text similarity score, "
                    "not an official ATS score or hiring prediction."
                )

                # ---------------- SKILL RESULTS ----------------

                st.markdown(
                    '<div class="section-title">✅ Matched Skills</div>',
                    unsafe_allow_html=True
                )

                if matched:
                    chips = "".join(
                        f'<span class="skill matched">✓ {html.escape(skill.title())}</span>'
                        for skill in matched
                    )
                    st.markdown(chips, unsafe_allow_html=True)
                else:
                    st.info("No matching skills found.")

                st.markdown(
                    '<div class="section-title">🎯 Skills to Improve</div>',
                    unsafe_allow_html=True
                )

                if missing:
                    chips = "".join(
                        f'<span class="skill missing">+ {html.escape(skill.title())}</span>'
                        for skill in missing
                    )
                    st.markdown(chips, unsafe_allow_html=True)
                else:
                    st.success("All identified job skills are present!")

                st.markdown(
                    '<div class="section-title">💡 Skills Found in Your Resume</div>',
                    unsafe_allow_html=True
                )

                if resume_skills:
                    st.write(", ".join(skill.title() for skill in resume_skills))
                else:
                    st.info("No listed skills detected.")

                # ---------------- DOWNLOAD REPORT ----------------

                report = f"""
AI RESUME ANALYZER REPORT
=========================

Text Similarity Score: {score:.2f}%

Matched Skills:
{', '.join(matched) if matched else 'None'}

Skills to Improve:
{', '.join(missing) if missing else 'None'}

Skills Found in Resume:
{', '.join(resume_skills) if resume_skills else 'None'}

Note: This is a TF-IDF text similarity result,
not an official ATS score or hiring prediction.
"""

                st.download_button(
                    label="📥 Download Analysis Report",
                    data=report,
                    file_name="resume_analysis_report.txt",
                    mime="text/plain",
                    use_container_width=True
                )

        except Exception as error:
            st.error(f"Unable to analyze the PDF: {error}")

# ---------------- FOOTER ----------------

st.markdown("""
<div class="footer">
    Built with ❤️ using Python, Streamlit and Machine Learning
    <br><br>
    AI Resume Analyzer | Student Portfolio Project
</div>
""", unsafe_allow_html=True)

