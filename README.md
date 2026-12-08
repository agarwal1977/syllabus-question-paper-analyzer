# Updated AI Syllabus & Question Paper Analyzer

## Features
- AI rephrases syllabus unit-wise and topic-wise while preserving technical meaning.
- AI extracts and rephrases questions in order.
- Detects marks shown in source paper; missing marks can be entered in an editable table.
- Compares question paper with syllabus and reports overall/unit-wise coverage, question alignment, marks-weighted alignment, and uncovered topics.
- CSV exports for rewritten syllabus, rewritten paper and analysis.

## Windows local setup
Python 3.10+ recommended. Extract ZIP, open Command Prompt in folder:

```powershell
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m streamlit run app.py
```
Open http://localhost:8501.

## AI rephrasing
Enter an OpenAI API key in the sidebar. The key is used only for the current app session and is not stored by the app. Default model: `gpt-4.1-mini`; change if your API account uses a different model. API usage may incur charges.
Without an API key, use fallback extraction; it segments text but does not AI-rephrase.

## GitHub + Streamlit Cloud
Create a GitHub repository and upload `app.py`, `requirements.txt`, and `README.md`. At https://share.streamlit.io/, connect GitHub, create app, choose repository/branch `main` and main file `app.py`, then deploy. Never commit API keys to GitHub. For hosted use, enter key at runtime or configure Streamlit Secrets.

## Formats
Searchable PDF, DOCX, TXT and Markdown. Scanned/image-only PDFs require OCR.

## Marks
Marks are extracted where printed in recognizable formats. Missing marks are left blank for manual assignment; the app does not invent a marks distribution. Marks-weighted alignment uses the marks entered by the user.

## Methodology caveat
Coverage is the share of syllabus topic entries whose best question match exceeds the selected similarity threshold. Marks-weighted alignment is the share of entered marks belonging to matched questions. These are indicative text-similarity measures, not definitive proof of conceptual equivalence or learning-outcome attainment. Faculty must review AI rewrites and matches, particularly tables, equations, diagrams, multi-part questions and technical language.
