# Syllabus–Question Paper Coverage Analyzer

## Run on Windows
Install Python 3.10+, extract this ZIP, open Command Prompt in the folder, then run:

```powershell
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m streamlit run app.py
```
Open http://localhost:8501.

## Upload
Upload a syllabus and question paper in searchable PDF, DOCX, TXT or MD format. Scanned PDFs need OCR before upload.

## Matching
- Semantic embeddings use Sentence-Transformer `all-MiniLM-L6-v2` (downloads model on first use).
- TF-IDF is a faster lexical matching option.
- The app reports estimated syllabus-segment coverage, unit-wise coverage, question mapping, weakly matched topics and optional marks-weighted alignment.
- CSV reports can be downloaded.

## GitHub + Streamlit Cloud
Create a repository, upload `app.py`, `requirements.txt`, and `README.md`, then deploy from https://share.streamlit.io/ with main file `app.py`.

## Methodology caveat
Coverage is the proportion of extracted syllabus topic segments whose best question match exceeds the selected similarity threshold. It is an indicative text-similarity measure, not proof of conceptual equivalence, learning-outcome alignment, difficulty balance or regulatory compliance. Faculty must review. Question segmentation is heuristic. Scanned PDFs need OCR. Semantic mode downloads a pretrained model at first run.
