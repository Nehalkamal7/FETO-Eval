import json
from pathlib import Path
from feto_eval.cli import (
    estimate_tokens,
    main,
    run_benchmark,
    score_accuracy,
    score_grounding,
    summarize,
)


def test_scoring_helpers():
    assert estimate_tokens("hello world!") == 3
    assert score_accuracy("Uses PostgreSQL Row Level Security", ["Row Level Security", "PostgreSQL"]) == 1.0
    grd, risk = score_grounding("Supabase Row Level Security isolates tenants", "Supabase Row Level Security isolates tenants")
    assert grd == 1.0 and risk == 0.0


def test_demo_benchmark_and_reports(tmp_path: Path):
    suite = Path(__file__).parent.parent / "benchmarks" / "sample_suite.json"
    json_out = tmp_path / "out.json"
    html_out = tmp_path / "report.html"
    rc = main([
        "--suite", str(suite),
        "--providers", "gemini,groq,ollama",
        "--demo",
        "--json", str(json_out),
        "--html", str(html_out),
    ])
    assert rc == 0
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert len(payload["summary"]) == 3
    assert len(payload["results"]) == 9
    assert "FETO-Eval" in html_out.read_text(encoding="utf-8")


def test_missing_api_key_graceful_error(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    res = run_benchmark(
        [{"id": "t1", "context": "ctx", "question": "q", "expected_keywords": ["x"]}],
        ["gemini"],
        demo=False,
    )
    assert res[0].error is not None and "GEMINI_API_KEY" in res[0].error
    s = summarize(res)
    assert s[0]["ok"] == 0
