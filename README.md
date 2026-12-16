# MindfulApps — Beyond Star Ratings

This is the Streamlit dashboard package for the mobile-app review project.

## Package contents

- `app.py` — dashboard application (the Streamlit entry point)
- `requirements.txt` — Python packages installed by Streamlit Community Cloud
- `.streamlit/config.toml` — Streamlit server and upload configuration
- `.gitignore` — helps prevent datasets and local files from being committed

## Deploy on Streamlit Community Cloud

Streamlit Community Cloud deploys from a GitHub repository; it does not deploy a ZIP directly.

1. Extract this ZIP on your computer.
2. In your GitHub repository, choose **Add file → Upload files**.
3. Upload `app.py`, `requirements.txt`, `.gitignore`, and the `.streamlit` folder (including `config.toml`). Keep `app.py` in the repository root.
4. Commit the uploaded files.
5. Open <https://share.streamlit.io/> and choose **Create app**.
6. Select your repository, branch `main`, and main file path `app.py`, then deploy.

## Data privacy and upload

The review datasets are intentionally not included. Do not commit Excel/CSV review data to a public GitHub repository. After deployment, upload the approved dataset file(s) through the dashboard's sidebar uploader.

Expected columns include app name, review text, rating, language, date/time, country, and/or region. The app recognises common alternative column names, but the required fields are app name, review text, and rating.

## Important limits and interpretation

- This is a descriptive dashboard, not the complete NLP analysis. It does not run LDA/BERTopic, a trained text-sentiment model, OLS, or Ordered Logit/Probit.
- Positive/neutral/negative groups are derived from star ratings (1–2, 3, and 4–5 respectively), not independently inferred from review text.
- Word and bigram frequencies are exploratory counts, not topic-model results.
- Streamlit Community Cloud's free resources are limited. Large workbooks (especially multiple files with hundreds of thousands of rows) may exceed available memory or take a long time to load. Start by testing with one approved file or a smaller validated CSV. Do not assume both full workbooks will fit on the free tier.
- Uploaded data is processed by the running app; this package does not provide a persistent database.

## Run locally (optional)

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
