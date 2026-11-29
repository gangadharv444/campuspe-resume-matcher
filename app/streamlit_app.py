"""Provide a small local interface for text and PDF resume analysis."""

from __future__ import annotations

import streamlit as st

from src.predict import extract_resume_pdf, predict


def _show_assessment(title: str, assessment: dict[str, object]) -> None:
    """Keep unknown candidate information visible beside the requirement status."""
    st.subheader(title)
    required = assessment.get("required_years", assessment.get("required"))
    candidate = assessment.get("candidate_years", assessment.get("candidate"))
    st.write(f"Required: {'Not stated' if required is None else required}")
    st.write(f"Candidate: {'Not stated' if candidate is None else candidate}")
    st.write(f"Status: **{assessment['status']}**")


def main() -> None:
    """Render the complete prediction contract so users can inspect its evidence."""
    st.set_page_config(page_title="Resume-Job Matcher", layout="wide")
    st.title("Resume-Job Suitability Matcher")
    st.caption("A local synthetic-data demonstration; not a hiring decision.")

    input_mode = st.radio("Resume input", ("Paste text", "Upload PDF"), horizontal=True)
    resume_text = ""
    if input_mode == "Paste text":
        resume_text = st.text_area("Resume", height=280, placeholder="Paste resume text here")
    else:
        uploaded = st.file_uploader("Upload a PDF resume", type=("pdf",))
        if uploaded is not None:
            resume_text, failed = extract_resume_pdf(uploaded.getvalue())
            if failed or not resume_text:
                st.error("Could not extract readable text from this PDF. Try another PDF or paste text.")
                resume_text = ""
            else:
                resume_text = st.text_area(
                    "Extracted resume text",
                    value=resume_text,
                    height=280,
                    key=f"pdf-text-{uploaded.name}-{uploaded.size}",
                )

    job_description = st.text_area(
        "Job description",
        height=220,
        placeholder="Paste the job description here",
    )

    if not st.button("Analyze", type="primary"):
        return

    result = predict(resume_text, job_description)
    score_column, suitability_column, confidence_column = st.columns(3)
    with score_column:
        st.metric("Suitability score", f"{result['score']}/100")
        st.progress(result["score"])
    with suitability_column:
        st.metric("Suitability", result["suitability"])
    with confidence_column:
        st.metric("Model confidence", f"{result['confidence']:.1%}")

    if result["suitability"] == "Suitable":
        st.success(result["suitability"])
    elif result["suitability"] == "Partially Suitable":
        st.warning(result["suitability"])
    else:
        st.error(result["suitability"])

    matched, missing = st.columns(2)
    with matched:
        st.subheader("Matched skills")
        st.write(result["matched_skills"] or ["No matched taxonomy skills found."])
    with missing:
        st.subheader("Confirmed missing mandatory skills")
        st.write(
            result["missing_mandatory_skills"]
            or ["No confirmed mandatory skill gaps identified."]
        )

    st.subheader("Unverified requirements")
    st.write(result["unverified_requirements"] or ["No unverified requirements identified."])

    experience_column, qualification_column = st.columns(2)
    with experience_column:
        _show_assessment("Experience assessment", result["experience_assessment"])
    with qualification_column:
        _show_assessment("Qualification assessment", result["qualification_assessment"])

    st.subheader("Explanation")
    st.write(result["explanation"])
    st.subheader("Warnings")
    st.write(result["warnings"] or ["None"])


if __name__ == "__main__":
    main()
