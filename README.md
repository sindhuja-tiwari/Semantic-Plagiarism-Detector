# PlagiarismIQ: paraphrase-aware plagiarism detection

[![tests](https://github.com/sindhuja-tiwari/Semantic-Plagiarism-Detector/actions/workflows/tests.yml/badge.svg)](https://github.com/sindhuja-tiwari/Semantic-Plagiarism-Detector/actions/workflows/tests.yml)

Compares a reference text with a suspect text and estimates how likely it is plagiarised, including
when the wording has been changed. A keyword matcher misses a paraphrase; this scores meaning as well
as shared words, and shows which words drove the verdict.

**Live demo:** https://plagiarism-detector-through-sentiment-analysis-r1s6-m30sv3uqd.vercel.app/
(runs a lightweight simulation in your browser, see [Two ways to run it](#two-ways-to-run-it))

## Pipeline

```
BM25  →  SBERT  →  Cross-encoder  →  SHAP
```

| Stage | Python backend (real models) | Browser demo (simulation) |
| --- | --- | --- |
| BM25 | `rank_bm25` lexical score | share of the suspect text's content words found in the reference |
| SBERT | `all-MiniLM-L6-v2` cosine similarity | bag-of-words cosine similarity |
| Cross-encoder | `cross-encoder/stsb-roberta-base` similarity score | a weighted blend of the two scores above, plus a small seeded jitter |
| SHAP | token attributions from the real model | attribution-style numbers generated from word overlap, not computed from a model |

The verdict comes from the cross-encoder score and your threshold:

- **Likely plagiarism** if the score is at or above the threshold,
- **Possible paraphrase** if it is below the threshold but at least 70% of it,
- **No significant similarity** otherwise.

## Two ways to run it

**1. Browser demo (what the Vercel link serves).** Static HTML, CSS and JavaScript, no server and no
models. The scores are simulated from word overlap, so it is good for exploring the interface and
poor at the thing the project is about: it cannot see that two sentences mean the same thing with
different words. Its own first sample (the doctor and physician paraphrase) scores about 40%, which
the default 70% threshold reports as "no significant similarity". The same input always gives the
same result.

**2. Python backend (real models).** A Flask API runs the actual BM25, SBERT, cross-encoder and SHAP
pipeline. When the page is served by this API, it uses it automatically and only falls back to the
browser simulation if the request fails. The first request downloads the models (the cross-encoder
is roughly 500 MB, see the comments in `pipeline.py`).

```bash
pip install -r requirements.txt
python api.py                      # http://localhost:5000
```

For production use `gunicorn -w 1 -b 0.0.0.0:5000 "api:create_app()"`. Set `SBERT_MODEL` or
`CE_MODEL` to use different models; `cross-encoder/stsb-distilroberta-base` is a smaller one (about
300 MB).

## API

```bash
curl -X POST localhost:5000/api/analyse -H "Content-Type: application/json" -d '{
  "text_a": "The physician examined the patient and prescribed antibiotics.",
  "text_b": "A doctor assessed the individual and recommended antibiotic medication.",
  "threshold": 0.70,
  "run_shap": true
}'
```

The response has `bm25_score`, `sbert_score`, `ce_score` (all 0 to 1), `shap_tokens`, `model_used`,
`verdict` (`plagiarism`, `warning` or `clear`), `verdict_label`, `verdict_detail` and `elapsed_ms`.
Both texts are required and each is limited to 10,000 characters. `GET /api/health` is a liveness
check.

## What the page shows

- Three-tier verdict and four score meters: BM25, SBERT, cross-encoder and Semantic Lift
  (cross-encoder minus BM25: a high lift means the texts are more alike in meaning than in wording,
  which is typical of paraphrasing).
- Phrase highlighting in the suspect text: exact match, stem match, or semantic match.
- SHAP panel: the words that pushed the score up or down.
- Sentence table: each suspect sentence matched to its closest reference sentence by word overlap,
  with a High, Medium or Low risk label.
- A threshold slider (40% to 90%), a switch to skip SHAP for speed, and three sample pairs.

The highlighting and sentence table are always computed in the browser from word overlap, in both
modes. Only the three scores, the verdict and the SHAP panel come from the Python backend.

## Evaluating the models

`sts_pipeline.py` runs the retrieval, re-ranking and cross-encoder stages on the STS Benchmark and
reports Pearson r, Spearman ρ, MRR@k and Recall@k, then walks one paraphrase pair through every stage
and prints SHAP explanations.

```bash
python sts_pipeline.py
```

Results are not recorded here yet.

## Tests

```bash
pip install flask flask-cors pytest
pytest -q
```

The API tests replace the ML pipeline with a stub, so they need none of the heavy dependencies and
run in about a second. They cover the page and file serving, input validation, and the verdict
thresholds.

## Files

```
index.html, app.js, style.css   frontend (also deployed to Vercel as a static site)
api.py                          Flask API; serves the frontend and POST /api/analyse
pipeline.py                     BM25, SBERT, cross-encoder and SHAP stages used by the API
sts_pipeline.py                 STS Benchmark evaluation and walkthrough
tests/                          API tests (stubbed pipeline)
vercel.json                     static deployment config
```

## Limitations

- The hosted demo is the browser simulation, not the real models. Hosting the Python backend
  (it needs a host that can run PyTorch and download the models) would make the live demo match the code.
- Scores are similarity estimates, not proof of plagiarism. Review the highlighted passages before
  drawing any conclusion about a person.
