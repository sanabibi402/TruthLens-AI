# TruthLens AI — Runnable Prototype v0.1

A Streamlit web prototype for a BSCS Final Year Project exploring multilingual suspicious-message screening and news-claim triage.

## Important research limitation
The bundled CSV contains **hand-written illustrative examples only**. The model is trained on this tiny sample to make the interface runnable. Its predictions and confidence are not reliable real-world determinations. Do not report its performance as research results and do not call a message factually true/false based on this demo.

The current labels mean:
- `suspicious`: example contains scam-like patterns
- `needs_review`: neutral/ordinary example that still requires independent verification

## Run locally
Requires Python 3.10+.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Run using Google Colab (Android-friendly)
1. Upload/extract this project ZIP in Google Drive.
2. In Colab, mount Drive:
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   ```
3. Change directory to the extracted project folder:
   ```python
   %cd /content/drive/MyDrive/TruthLens_AI
   ```
4. Install packages:
   ```python
   !pip install -r requirements.txt
   ```
5. Start Streamlit with a tunnel provider of your choice. A tunnel is required to view a Streamlit server from a phone browser; Colab does not automatically expose localhost. For a stable public demo, deploy from GitHub using Streamlit Community Cloud.

## Deploy free with Streamlit Community Cloud
1. Create a GitHub account and a new repository.
2. Upload all project files, preserving the `data/` folder.
3. Open https://share.streamlit.io and sign in with GitHub.
4. Create app, select your repository, branch `main`, and entrypoint `app.py`.
5. Deploy. Streamlit uses `requirements.txt` to install dependencies.

See: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app

## Project structure
- `app.py` — Streamlit interface and demo ML pipeline
- `requirements.txt` — dependencies
- `data/sample_training_data.csv` — illustrative demo training data
- `README.md` — setup and deployment guide

## Next FYP development steps
1. Obtain and review properly licensed, documented Urdu and English datasets.
2. Map source labels to a documented label schema.
3. Deduplicate and inspect samples; prevent train/test leakage.
4. Split by source/time where appropriate.
5. Train baseline models and evaluate precision, recall, F1 and confusion matrix.
6. Add a separately evaluated scam classifier.
7. Add OCR and evidence retrieval only after the baseline works.
