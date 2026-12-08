"""NLP helper functions for the Resume Analyser app."""

from pathlib import Path
import re
import joblib
import pdfplumber

# Paths relative to this file so the app works from any folder
BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "resume_model.joblib"
SKILLS_PATH = BASE_DIR / "skills.txt"

DEGREES = [
    "b.tech", "m.tech", "b.e", "m.e", "b.sc", "m.sc",
    "bca", "mca", "mba", "b.com", "m.com", "bba", "phd", "diploma",
]


def load_model():
    """Load the pre-trained scikit-learn pipeline from disk."""
    return joblib.load(MODEL_PATH)


def read_pdf(file) -> str:
    """Extract and join text from all pages of a PDF path or uploaded file."""
    if hasattr(file, "seek"):
        file.seek(0)
    with pdfplumber.open(file) as pdf:
        pages = [page.extract_text() or "" for page in pdf.pages]
    return "\n".join(pages).strip()


def find_email(text: str) -> str:
    """Return the first email address found in text, or 'Not found'."""
    pattern = r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"
    match = re.search(pattern, text)
    return match.group(0) if match else "Not found"


def find_phone(text: str) -> str:
    """Return the first phone number (9+ digits) found in text, or 'Not found'."""
    pattern = r"(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{2,5}\)?[\s.-]?){1,2}\d{3,5}"
    for match in re.finditer(pattern, text):
        candidate = match.group(0).strip()
        if sum(ch.isdigit() for ch in candidate) >= 9:
            return candidate
    return "Not found"


def find_skills(text: str) -> list[str]:
    """Return a sorted list of unique skills from skills.txt found in text."""
    lower_text = text.lower()
    skills = SKILLS_PATH.read_text(encoding="utf-8").splitlines()
    found = set()
    for skill in skills:
        skill = skill.strip().lower()
        if skill and re.search(rf"\b{re.escape(skill)}\b", lower_text):
            found.add(skill)
    return sorted(found)


def find_degrees(text: str) -> list[str]:
    """Return a sorted list of unique degree names found in text."""
    lower_text = text.lower()
    found = set()
    for degree in DEGREES:
        if re.search(rf"\b{re.escape(degree)}\b", lower_text):
            found.add(degree)
    return sorted(found)


def predict_category(text: str, model=None) -> str:
    """Predict the job category for the given resume text."""
    if model is None:
        model = load_model()
    prediction = model.predict([text.lower()])
    return str(prediction[0])


def analyse(file, model=None) -> dict:
    """Read a resume PDF and return extracted details and predicted category."""
    text = read_pdf(file)
    return {
        "email": find_email(text),
        "phone": find_phone(text),
        "skills": find_skills(text),
        "education": find_degrees(text),
        "category": predict_category(text, model=model),
    }
