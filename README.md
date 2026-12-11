# Bangla Medical AI – Healthcare Text Classification System

A multi-page Streamlit web application for multi-label Bengali (and experimental English) healthcare symptom text classification, built on top of an existing verified **TF-IDF + One-vs-Rest Logistic Regression** model bundle.

> **Educational & Research Disclaimer:**
> This application provides AI-generated text classification results for educational and research purposes only. It does not provide medical diagnosis or treatment recommendations. The predictions may be inaccurate or incomplete. Please consult a qualified healthcare professional for medical concerns.

---

## Verified Model Bundle

The application exclusively uses the verified 3-file pipeline copied into `models/`:

- `models/final_logistic_regression_model.pkl` — `OneVsRestClassifier(LogisticRegression(class_weight="balanced", max_iter=1000))`
- `models/final_tfidf_vectorizer.pkl` — `TfidfVectorizer(analyzer="word", ngram_range=(1, 2), max_features=3000, sublinear_tf=True)` (`689` features)
- `models/final_label_binarizer.pkl` — `MultiLabelBinarizer` (`22` Bengali healthcare labels)

**Inference Pipeline:**
`User Input` → `Validation` → `Saved TF-IDF Vectorizer (689 features)` → `Logistic Regression predict_proba()` → `Threshold (default 0.40)` → `MultiLabelBinarizer.inverse_transform()` → `Score-Ranked Labels`

---

## Project Structure

```text
AI_Healthcare_Risk_Assessment/
├── app.py                              # Streamlit entrypoint & multi-page navigation
├── requirements.txt                    # Tested Python dependencies with version markers
├── README.md                           # Project & deployment documentation
├── .gitignore                          # Excludes .venv, caches, secrets, and dataset/
├── .streamlit/
│   └── config.toml                     # Healthcare theme configuration
├── assets/
│   └── styles.css                      # Custom CSS & Bengali typography styling
├── models/                             # Verified 689-feature, 22-label inference bundle
│   ├── final_logistic_regression_model.pkl
│   ├── final_tfidf_vectorizer.pkl
│   └── final_label_binarizer.pkl
├── pages/
│   ├── 1_Home.py                       # Landing dashboard & quick navigation
│   ├── 2_AI_Classification.py          # Symptom classification UI & score visualization
│   ├── 3_Model_Performance.py          # Saved test-set report & Plotly charts
│   ├── 4_Dataset_Information.py        # Read-only aggregate dataset analytics
│   └── 5_About_Project.py              # Project overview, workflow, limitations & team info
├── saved_models/
│   ├── final_classification_report.csv # Held-out test-set classification report
│   └── final_error_analysis.csv        # Held-out test-set exact-match summary
├── utils/
│   ├── model_loader.py                 # Joblib loader & strict compatibility validation
│   ├── predictor.py                    # Input validation & multi-label inference pipeline
│   ├── data_loader.py                  # Read-only report & aggregate dataset loader
│   └── ui_components.py                # Shared CSS loader, KPI cards & disclaimers
├── dataset/                            # Local only (excluded via .gitignore)
├── notebooks/                          # Local only (excluded via .gitignore)
└── .venv/                              # Local only (excluded via .gitignore)
```

---

## Setup & Installation

### 1. Python Version Note
- **Recommended (Python 3.11 or 3.12):** Matches the original `scikit-learn==1.6.1` artifact serialization version with pre-built wheels.
- **Local Test Environment (Python 3.14.0):** On systems where only Python 3.14 is installed, `scikit-learn==1.6.1` has no pre-built `cp314` wheel and fails source compilation. `requirements.txt` automatically selects `scikit-learn==1.10.0` for Python `>=3.14`, which has been verified to load the bundle and run inference cleanly.

### 2. Create and Activate Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Run the Application
```powershell
.\.venv\Scripts\streamlit.exe run app.py
```
Then open the local URL printed by Streamlit (typically `http://localhost:8501`).

---

## Model & Dataset Limitations

1. **Training Domain (`patient_symptom`):** The verified classifier was trained on Bengali `patient_symptom`-style text, not general drug descriptions (`চিকিৎসা পাঠ্য`) or English medical notes.
2. **English & Out-of-Vocabulary Input:** Because the saved 689-feature TF-IDF vocabulary is Bengali, English-only inputs match `0` vocabulary features and receive baseline intercept-only scores.
3. **Tokenization Behavior:** The saved `TfidfVectorizer` uses scikit-learn's default word regex (`\b\w\w+\b`), which splits Bengali words around Unicode vowel signs (matras). Input preprocessing is intentionally kept identical to training.
4. **Small Dataset & Test Split:** The audited dataset has `200` records (`146` valid, `54` flagged invalid/corrected), and the saved test report covers `21` samples (`40` positive label occurrences), with `0.00` F1 on a few sparse test classes.
5. **Estimated Classifier Scores:** Displayed scores are raw model estimates (`predict_proba`), **not** clinically calibrated probabilities or medical risk percentages.

---

## GitHub & Streamlit Community Cloud Deployment

1. **Privacy & Artifact Check Before Pushing:**
   - `.gitignore` excludes `dataset/` so the original Excel dataset is **not** published to GitHub.
   - Verify that you have permission to share the small `.pkl` artifacts in `models/` (`~161 KB` total) and `saved_models/` before pushing to a public repository; if not, exclude `saved_models/` or store models in private storage.
2. **Push to GitHub:**
   ```bash
   git init
   git add .
   git commit -m "Initial Bangla Medical AI Streamlit application"
   git branch -M main
   git remote add origin <your-github-repo-url>
   git push -u origin main
   ```
3. **Deploy on Streamlit Community Cloud:**
   - Sign in at [share.streamlit.io](https://share.streamlit.io) and connect your GitHub repository.
   - Set **Main file path** to `app.py`.
   - Select **Python 3.11** or **Python 3.12** in **Advanced settings** so `scikit-learn==1.6.1` installs directly from pre-built wheels via `requirements.txt`.
   - Note: Because `dataset/` is excluded from git, Page 4 (`Dataset Information`) will gracefully display a user-friendly missing-dataset notice unless you choose to provide aggregate stats or mount data securely.
