
import streamlit as st
import re
import io
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="AI Resume Analyzer", page_icon="📄")

st.title("📄 AI Resume Analyzer")
st.write("Analyze your resume against a job description.")

resume = st.file_uploader("Upload your Resume (PDF)", type=["pdf"])

job_description = st.text_area(
    "Paste the Job Description",
    height=200
)

skills = [
    "python", "java", "c++", "sql", "html", "css",
    "javascript", "machine learning", "deep learning",
    "data science", "flask", "django", "git",
    "communication", "problem solving", "react"
]

if st.button("Analyze Resume"):

    if resume is None or not job_description.strip():
        st.warning("Please upload a resume and enter a job description.")

    else:
        try:
            pdf = PdfReader(io.BytesIO(resume.getvalue()))

            resume_text = " ".join(
                page.extract_text() or "" for page in pdf.pages
            )

            if not resume_text.strip():
                st.error("No readable text found. Please use a text-based PDF.")
            else:
                vectorizer = TfidfVectorizer(stop_words="english")

                vectors = vectorizer.fit_transform([
                    resume_text,
                    job_description
                ])

                score = cosine_similarity(
                    vectors[0:1], vectors[1:2]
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

                st.subheader("Analysis Results")

                st.metric("Text Similarity Score", f"{score:.2f}%")

                st.subheader("Matched Skills")
                if matched:
                    st.success(", ".join(matched))
                else:
                    st.info("No matching skills found.")

                st.subheader("Skills to Improve")
                if missing:
                    st.warning(", ".join(missing))
                else:
                    st.success("All identified job skills are present!")

                st.subheader("Resume Skills")
                st.write(", ".join(resume_skills) or "No listed skills detected.")

        except Exception as error:
            st.error(f"Unable to analyze the PDF: {error}")
