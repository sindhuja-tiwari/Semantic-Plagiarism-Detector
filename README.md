# PlagiarismIQ — Semantic Plagiarism Detector

<p align="center">
  <strong>Detect textual similarity beyond exact word matching.</strong>
</p>

<p align="center">
  <a href="https://plagiarism-detector-through-sentiment-analysis-r1s6-m30sv3uqd.vercel.app/">
    <img src="https://img.shields.io/badge/Live%20Demo-Visit%20PlagiarismIQ-7C3AED?style=for-the-badge&logo=vercel&logoColor=white" alt="Live Demo">
  </a>
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/JavaScript-Vanilla-F7DF1E?style=for-the-badge&logo=javascript&logoColor=black" alt="JavaScript">
  <img src="https://img.shields.io/badge/NLP-Semantic%20Analysis-0EA5E9?style=for-the-badge" alt="NLP">
</p>

---

## Overview

**PlagiarismIQ** is a web-based plagiarism and semantic text similarity detection project designed to identify similarities between two pieces of text, including cases where the original wording has been changed through paraphrasing.

Unlike basic plagiarism checkers that primarily rely on exact keyword matching, this project explores a multi-stage Natural Language Processing (NLP) approach combining lexical retrieval, semantic embeddings, cross-encoder scoring, and explainability.

The project includes an interactive browser-based application and a Python-based NLP pipeline.

## Live Demo

**Try the application here:**

[Launch PlagiarismIQ →](https://plagiarism-detector-through-sentiment-analysis-r1s6-m30sv3uqd.vercel.app/)

Compare two text samples, explore similarity scores, adjust detection sensitivity, and inspect sentence-level comparisons.

## Key Features

- **Multi-level similarity analysis:** Combines lexical and semantic similarity signals.
- **BM25 scoring:** Evaluates shared terms using lexical matching.
- **Semantic similarity:** Uses embedding-based similarity in the Python NLP implementation.
- **Cross-encoder scoring:** Provides a more detailed comparison of text pairs in the Python implementation.
- **Explainability:** Includes SHAP-based token attribution in the Python pipeline.
- **Sentence-level comparison:** Identifies the closest matching sentence between two texts.
- **Adjustable detection threshold:** Allows users to control detection sensitivity.
- **Interactive visualization:** Displays similarity scores, verdicts, and highlighted phrases.
- **Sample inputs:** Makes it easy to explore the application without preparing text manually.

## NLP Pipeline

The Python implementation follows this four-stage architecture:

```text
       Input Text A + Input Text B
                    |
                    v
          Stage 1: BM25 Retrieval
          Lexical Similarity
                    |
                    v
          Stage 2: SBERT
          Semantic Embeddings
                    |
                    v
          Stage 3: Cross-Encoder
          Pairwise Similarity Scoring
                    |
                    v
          Stage 4: SHAP
          Token-Level Explainability
                    |
                    v
          Similarity Analysis
```

### Stage 1 — BM25

Uses lexical retrieval to measure overlapping terms between two text inputs.

### Stage 2 — SBERT

Uses Sentence-BERT embeddings to capture semantic relationships between sentences, even when their wording differs.

### Stage 3 — Cross-Encoder

Jointly processes text pairs to produce a more detailed similarity score.

### Stage 4 — SHAP Explainability

Uses SHAP attribution to identify tokens that contribute to the model's similarity prediction.

## Technology Stack

| Component | Technologies |
|---|---|
| Frontend | HTML, CSS, JavaScript |
| Backend | Python, Flask |
| NLP | BM25, Sentence-Transformers |
| Deep Learning | PyTorch, Hugging Face Transformers |
| Explainability | SHAP |
| Data Processing | NumPy, Pandas, SciPy |
| Deployment | Vercel (frontend) |

## Project Structure

```text
Plagiarism-Detector-through-Sentiment-Analysis/
│
├── Live Demo/
├── api.py
├── pipeline.py
├── sts_pipeline.py
├── index.html
├── app.js
├── style.css
├── requirements.txt
├── vercel.json
└── README.md
```

## Running Locally

### 1. Clone the repository

```bash
git clone https://github.com/sindhuja-tiwari/Plagiarism-Detector-through-Sentiment-Analysis.git

cd Plagiarism-Detector-through-Sentiment-Analysis
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

**macOS / Linux**
```bash
source venv/bin/activate
```

**Windows**
```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Start the Flask application

```bash
python api.py
```

### 5. Open the application

Visit:

```text
http://localhost:5000
```

**Note:** The Vercel deployment currently serves the static frontend. The full Python NLP pipeline requires a separately running backend. If the API is unavailable, the frontend uses its client-side fallback implementation, which is an approximation rather than actual SBERT, cross-encoder, or SHAP inference.

## Future Improvements

- Integrate the Python NLP backend with the deployed frontend.
- Add document upload support (PDF and DOCX).
- Build a larger plagiarism evaluation dataset.
- Evaluate model performance using precision, recall, F1-score, and ROC-AUC.
- Add similarity comparison against a document corpus.
- Improve sentence-level explanations and visualization.
- Introduce multilingual plagiarism detection.

## Limitations

- Similarity scores are indicators, not definitive proof of plagiarism.
- The deployed frontend fallback does not execute the full transformer-based NLP pipeline.
- The Python backend requires model downloads and sufficient computational resources.
- Semantic similarity does not necessarily imply copied content.

## Author

**Sindhuja Tiwari**

GitHub: [@sindhuja-tiwari](https://github.com/sindhuja-tiwari)

---

<p align="center">
  If you find this project interesting, consider giving it a ⭐
</p>
