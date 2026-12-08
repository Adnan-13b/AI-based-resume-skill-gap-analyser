"""Streamlit web app for Resume Analyser."""

from concurrent.futures import ThreadPoolExecutor
import html
import io
import streamlit as st
from analyser import analyse, load_model, read_pdf

st.set_page_config(page_title="Resume Analyser", layout="centered")

# Simple warm paper-and-ink theme (no neon/purple gradients)
st.markdown(
    """
    <style>
    .stApp {
        background-color: #F6F3EC;
        color: #1F1E1A;
    }
    .header-box {
        border-bottom: 2px solid #D8D2C5;
        padding-bottom: 0.75rem;
        margin-bottom: 1.25rem;
    }
    .header-box h1 {
        color: #1F1E1A;
        margin-bottom: 0.2rem;
    }
    .header-box p {
        color: #5E5B52;
        margin: 0;
    }
    .result-card {
        background-color: #FFFDF9;
        border: 1px solid #DFD9CC;
        border-left: 4px solid #B5492B;
        border-radius: 6px;
        padding: 1rem 1.2rem;
        margin-bottom: 1rem;
    }
    .result-title {
        font-size: 1.1rem;
        font-weight: 700;
        color: #1F1E1A;
        margin-bottom: 0.6rem;
    }
    .result-row {
        margin: 0.3rem 0;
        color: #2E2C26;
    }
    .category-badge {
        display: inline-block;
        background-color: #2E5A44;
        color: #FFFDF9;
        padding: 0.15rem 0.6rem;
        border-radius: 4px;
        font-size: 0.9rem;
        font-weight: 600;
    }
    .skill-tag {
        display: inline-block;
        background-color: #EFEAE0;
        color: #1F1E1A;
        border: 1px solid #D8D2C5;
        padding: 0.15rem 0.5rem;
        border-radius: 4px;
        font-size: 0.85rem;
        margin: 0.15rem 0.25rem 0.15rem 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="header-box">
        <h1>AI Based Resume Skill Gap Analyser</h1>
        <p>Upload PDFs</p>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_model():
    """Load and cache the trained resume classification model."""
    return load_model()


def process_resume(name: str, file_bytes: bytes, model) -> dict:
    """Analyse a single PDF in a worker thread and return its result or message."""
    try:
        text = read_pdf(io.BytesIO(file_bytes))
        if not text:
            return {"name": name, "warning": "No readable text found in this PDF. Scanned (image-only) PDFs are not supported."}
        results = analyse(io.BytesIO(file_bytes), model=model)
        return {"name": name, "results": results}
    except Exception as error:
        return {"name": name, "error": f"Could not read this PDF file. Please try another file. ({error})"}


def render_card(item: dict) -> None:
    """Display one resume's results inside a simple styled card."""
    results = item["results"]
    name = html.escape(item["name"])
    email = html.escape(results["email"])
    phone = html.escape(results["phone"])
    education = html.escape(", ".join(results["education"]) if results["education"] else "Not found")
    category = html.escape(results["category"])

    if results["skills"]:
        skills_html = "".join(f'<span class="skill-tag">{html.escape(s)}</span>' for s in results["skills"])
    else:
        skills_html = "No matching skills found"

    st.markdown(
        f"""
        <div class="result-card">
            <div class="result-title">{name}</div>
            <div class="result-row"><strong>Category:</strong> <span class="category-badge">{category}</span></div>
            <div class="result-row"><strong>Email:</strong> {email}</div>
            <div class="result-row"><strong>Phone:</strong> {phone}</div>
            <div class="result-row"><strong>Education:</strong> {education}</div>
            <div class="result-row"><strong>Skills:</strong><br>{skills_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


uploaded_files = st.file_uploader(
    "Upload your resume(s) (PDF only)",
    type=["pdf"],
    accept_multiple_files=True,
)

if uploaded_files:
    model = get_model()
    with st.spinner(f"Analysing {len(uploaded_files)} resume(s)..."):
        with ThreadPoolExecutor() as executor:
            items = list(
                executor.map(
                    lambda f: process_resume(f.name, f.getvalue(), model),
                    uploaded_files,
                )
            )

    for item in items:
        if "warning" in item:
            st.subheader(item["name"])
            st.warning(item["warning"])
        elif "error" in item:
            st.subheader(item["name"])
            st.error(item["error"])
        else:
            render_card(item)
