"""API tests. The heavy ML pipeline (torch, SBERT, SHAP) is replaced by a stub, so these
run in a second with only flask, flask-cors and pytest installed."""
import sys
import types

import pytest


@pytest.fixture
def client(monkeypatch):
    stub = types.ModuleType("pipeline")
    stub.CE = 0.80                                   # what the fake cross-encoder returns

    class PipelineConfig:
        def __init__(self, **kwargs):
            pass

    class _Cross:
        _model_name = "stub-cross-encoder"

    class PlagiarismPipeline:
        def __init__(self, cfg):
            self.cross = _Cross()

        def analyse(self, text_a, text_b, run_shap=True):
            return {"bm25_score": 0.5, "sbert_score": 0.7, "ce_score": stub.CE,
                    "shap_tokens": [], "model_used": "stub-cross-encoder"}

    stub.PipelineConfig, stub.PlagiarismPipeline = PipelineConfig, PlagiarismPipeline
    monkeypatch.setitem(sys.modules, "pipeline", stub)
    monkeypatch.delitem(sys.modules, "api", raising=False)
    import api
    api._pipeline = None
    test_client = api.create_app().test_client()
    test_client.stub = stub
    return test_client


def post(client, **body):
    body.setdefault("text_a", "The doctor examined the patient.")
    body.setdefault("text_b", "A physician assessed the sick person.")
    return client.post("/api/analyse", json=body)


def test_health(client):
    assert client.get("/api/health").get_json() == {"status": "ok"}


def test_frontend_files_are_served(client):
    for path, kind in (("/", "text/html"), ("/app.js", "javascript"), ("/style.css", "text/css")):
        r = client.get(path)
        assert r.status_code == 200, path
        assert kind in r.mimetype, path


def test_source_code_is_not_served(client):
    body = client.get("/api.py").get_data(as_text=True)
    assert "def create_app" not in body                  # falls back to the page, not the source
    assert "torch" not in client.get("/requirements.txt").get_data(as_text=True)


def test_unknown_api_path_is_a_json_404(client):
    r = client.get("/api/nope")
    assert r.status_code == 404
    assert r.get_json() == {"error": "not found"}


@pytest.mark.parametrize("body", [{"text_a": ""}, {"text_b": "   "}])
def test_both_texts_are_required(client, body):
    assert post(client, **body).status_code == 400


def test_text_over_the_limit_is_rejected(client):
    assert post(client, text_a="x" * 10_001).status_code == 400


@pytest.mark.parametrize("ce, threshold, verdict", [
    (0.80, 0.70, "plagiarism"),     # at or above the threshold
    (0.60, 0.70, "warning"),        # below it but at least 70% of it
    (0.30, 0.70, "clear"),
])
def test_verdict_follows_the_threshold(client, ce, threshold, verdict):
    client.stub.CE = ce
    r = post(client, threshold=threshold)
    assert r.status_code == 200
    data = r.get_json()
    assert data["verdict"] == verdict
    assert data["ce_score"] == ce and data["model_used"] == "stub-cross-encoder"
