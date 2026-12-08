# AI-based-resume-skill-gap-analyser
# Resume Analyser

A simple beginner-friendly NLP web app built with Streamlit that extracts key details from a resume PDF and predicts the job category using a pre-trained scikit-learn model.

## Setup & Run

1. Open a terminal in the `resume-analyser` folder.
2. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```
   > **Note:** Make sure the installed `scikit-learn` version matches the version used in Google Colab when training `resume_model.joblib` (for example, `pip install scikit-learn==<version>`).

3. Run the Streamlit app:
   ```bash
   streamlit run app.py
   ```

