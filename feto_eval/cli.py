from __future__ import annotations

import argparse
import html
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

# Pricing per 1M tokens (USD) — free tiers noted explicitly as $0.00
MODEL_PRICING: dict[str, tuple[float, float]] = {
    "gemini": (0.0, 0.0),      # Gemini AI Studio Free Tier
    "groq": (0.0, 0.0),        # Groq Free Tier
    "ollama": (0.0, 0.0),      # Local hardware ($0)
    "demo": (0.0, 0.0),
}

DEFAULT_MODELS: dict[str, str] = {
    "gemini": "gemini-2.5-flash",
    "groq": "llama-3.1-8b-instant",
    "ollama": "qwen2.5-coder:1.5b",
}


def _clip_words(text: str, limit: int = 160) -> str:
    clean = " ".join(text.split())
    if len(clean) <= limit:
        return clean
    cut = clean[:limit].rsplit(" ", 1)[0]
    return (cut if len(cut) >= limit * 0.5 else clean[:limit]).rstrip(" ,;:") + "…"


@dataclass
class CaseResult:
    case_id: str
    provider: str
    model: str
    latency_ms: float
    est_output_tokens: int
    tokens_per_sec: float
    accuracy_score: float
    grounding_score: float
    hallucination_risk: float
    est_cost_usd: float
    response_preview: str
    error: str | None = None


def estimate_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4) if text else 0


def _norm_bilingual(txt: str) -> str:
    txt = re.sub(r"[\u0610-\u061A\u064B-\u065F\u0670\u0640]", "", txt)
    txt = re.sub(r"[أإآٱ]", "ا", txt).replace("ى", "ي").replace("ة", "ه")
    return txt.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")).lower()


def score_accuracy(response: str, expected_keywords: list[str]) -> float:
    if not expected_keywords:
        return 1.0
    low = _norm_bilingual(response)
    hits = sum(1 for kw in expected_keywords if _norm_bilingual(kw) in low)
    return round(hits / len(expected_keywords), 3)


def score_grounding(response: str, context: str) -> tuple[float, float]:
    """Bilingual (AR/EN) lexical grounding ratio against provided RAG context.

    Returns (grounding_score, hallucination_risk) in [0.0, 1.0].
    """
    if not context.strip():
        return (1.0, 0.0)
    stop = {
        "the", "and", "for", "with", "that", "this", "from", "are", "was",
        "were", "have", "has", "not", "but", "you", "your", "can", "will",
        "into", "about", "using", "based", "when", "then", "also", "more",
        "context", "علي", "على", "الي", "الى", "من", "في", "عن", "مع", "هذا", "هذه", "ذلك",
    }
    def tokenize(txt: str) -> list[str]:
        return [w for w in re.findall(r"[\u0600-\u06FFa-z0-9_]{2,}", _norm_bilingual(txt)) if w not in stop]

    ctx_tokens = set(tokenize(context))
    ans_tokens = tokenize(response)
    if not ans_tokens:
        return (0.0, 1.0)
    grounded = sum(1 for w in ans_tokens if w in ctx_tokens)
    grounding = round(grounded / len(ans_tokens), 3)
    return (grounding, round(1.0 - grounding, 3))


def call_provider(provider: str, model: str, prompt: str, timeout: float = 30.0) -> str:
    if provider == "gemini":
        key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not key:
            raise RuntimeError("Missing GEMINI_API_KEY environment variable")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
        payload = {"contents": [{"role": "user", "parts": [{"text": prompt}]}]}
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["candidates"][0]["content"]["parts"][0]["text"]

    if provider == "groq":
        key = os.environ.get("GROQ_API_KEY", "").strip()
        if not key:
            raise RuntimeError("Missing GROQ_API_KEY environment variable")
        url = "https://api.groq.com/openai/v1/chat/completions"
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.1,
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"]

    if provider == "ollama":
        host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
        url = f"{host}/api/generate"
        payload = {"model": model, "prompt": prompt, "stream": False}
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data.get("response", "")

    raise ValueError(f"Unsupported provider: {provider}")


def run_benchmark(
    cases: list[dict[str, Any]],
    providers: list[str],
    demo: bool = False,
) -> list[CaseResult]:
    results: list[CaseResult] = []
    for provider in providers:
        model = DEFAULT_MODELS.get(provider, "demo-model")
        for idx, case in enumerate(cases):
            cid = str(case.get("id", f"case-{idx + 1}"))
            context = str(case.get("context", ""))
            question = str(case.get("question", ""))
            expected = list(case.get("expected_keywords", []))
            prompt = f"Context:\n{context}\n\nQuestion: {question}\nAnswer concisely using only the context."

            if demo:
                # Deterministic offline demo mode (zero network / zero API keys)
                base_ms = {"gemini": 410.0, "groq": 185.0, "ollama": 640.0}.get(provider, 300.0)
                latency = base_ms + (idx * 27.5)
                if provider == "ollama":
                    answer = f"Based on the context, {' '.join(expected[:2])} applies directly."
                else:
                    answer = f"Based on the context: {' '.join(expected)}. {context}"
                tok = estimate_tokens(answer)
                acc = score_accuracy(answer, expected)
                grd, risk = score_grounding(answer, context)
                results.append(
                    CaseResult(
                        case_id=cid,
                        provider=provider,
                        model=model,
                        latency_ms=round(latency, 1),
                        est_output_tokens=tok,
                        tokens_per_sec=round(tok / max(latency / 1000.0, 0.001), 1),
                        accuracy_score=acc,
                        grounding_score=grd,
                        hallucination_risk=risk,
                        est_cost_usd=0.0,
                        response_preview=_clip_words(answer, 145),
                    )
                )
                continue

            t0 = time.perf_counter()
            try:
                answer = call_provider(provider, model, prompt)
                latency = (time.perf_counter() - t0) * 1000.0
                tok = estimate_tokens(answer)
                in_rate, out_rate = MODEL_PRICING.get(provider, (0.0, 0.0))
                cost = (estimate_tokens(prompt) / 1e6) * in_rate + (tok / 1e6) * out_rate
                acc = score_accuracy(answer, expected)
                grd, risk = score_grounding(answer, context)
                results.append(
                    CaseResult(
                        case_id=cid,
                        provider=provider,
                        model=model,
                        latency_ms=round(latency, 1),
                        est_output_tokens=tok,
                        tokens_per_sec=round(tok / max(latency / 1000.0, 0.001), 1),
                        accuracy_score=acc,
                        grounding_score=grd,
                        hallucination_risk=risk,
                        est_cost_usd=round(cost, 6),
                        response_preview=_clip_words(answer, 145),
                    )
                )
            except (RuntimeError, urllib.error.URLError, KeyError, ValueError, TimeoutError) as exc:
                results.append(
                    CaseResult(
                        case_id=cid,
                        provider=provider,
                        model=model,
                        latency_ms=0.0,
                        est_output_tokens=0,
                        tokens_per_sec=0.0,
                        accuracy_score=0.0,
                        grounding_score=0.0,
                        hallucination_risk=1.0,
                        est_cost_usd=0.0,
                        response_preview="",
                        error=str(exc),
                    )
                )
    return results


def summarize(results: list[CaseResult]) -> list[dict[str, Any]]:
    by_prov: dict[str, list[CaseResult]] = {}
    for r in results:
        by_prov.setdefault(r.provider, []).append(r)

    summary = []
    for prov, items in by_prov.items():
        ok = [i for i in items if not i.error]
        if not ok:
            summary.append(
                {
                    "provider": prov,
                    "model": items[0].model,
                    "cases": len(items),
                    "ok": 0,
                    "avg_latency_ms": 0.0,
                    "avg_tok_s": 0.0,
                    "avg_accuracy": 0.0,
                    "avg_grounding": 0.0,
                    "avg_hallucination_risk": 1.0,
                    "total_cost_usd": 0.0,
                    "error": items[0].error,
                }
            )
            continue
        n = len(ok)
        summary.append(
            {
                "provider": prov,
                "model": ok[0].model,
                "cases": len(items),
                "ok": n,
                "avg_latency_ms": round(sum(x.latency_ms for x in ok) / n, 1),
                "avg_tok_s": round(sum(x.tokens_per_sec for x in ok) / n, 1),
                "avg_accuracy": round(sum(x.accuracy_score for x in ok) / n * 100, 1),
                "avg_grounding": round(sum(x.grounding_score for x in ok) / n * 100, 1),
                "avg_hallucination_risk": round(sum(x.hallucination_risk for x in ok) / n * 100, 1),
                "total_cost_usd": round(sum(x.est_cost_usd for x in ok), 6),
                "error": None,
            }
        )
    return summary


def format_table(summary: list[dict[str, Any]]) -> str:
    header = f"{'Provider':<10} {'Model':<22} {'OK':<6} {'Latency(ms)':>11} {'tok/s':>7} {'Acc%':>7} {'Ground%':>8} {'Halluc%':>8} {'Cost($)':>8}"
    sep = "-" * len(header)
    lines = [header, sep]
    for s in summary:
        if s["ok"] == 0:
            lines.append(f"{s['provider']:<10} {s['model']:<22} 0/{s['cases']:<4} ERROR: {s['error']}")
            continue
        lines.append(
            f"{s['provider']:<10} {s['model']:<22} {s['ok']}/{s['cases']:<4} "
            f"{s['avg_latency_ms']:>11.1f} {s['avg_tok_s']:>7.1f} {s['avg_accuracy']:>6.1f}% "
            f"{s['avg_grounding']:>7.1f}% {s['avg_hallucination_risk']:>7.1f}% ${s['total_cost_usd']:>7.4f}"
        )
    return "\n".join(lines)


def render_html_report(summary: list[dict[str, Any]], results: list[CaseResult]) -> str:
    rows = "".join(
        f"<tr><td>{html.escape(s['provider'])}</td><td><code>{html.escape(s['model'])}</code></td>"
        f"<td>{s['ok']}/{s['cases']}</td><td>{s['avg_latency_ms']} ms</td>"
        f"<td>{s['avg_tok_s']}</td><td>{s['avg_accuracy']}%</td>"
        f"<td>{s['avg_grounding']}%</td><td>{s['avg_hallucination_risk']}%</td>"
        f"<td>${s['total_cost_usd']:.4f}</td></tr>"
        for s in summary
    )
    detail_rows = "".join(
        f"<tr><td class='nw'>{html.escape(r.case_id)}</td><td class='nw'>{html.escape(r.provider)}</td>"
        f"<td class='nw'>{r.latency_ms} ms</td><td class='nw'>{round(r.accuracy_score*100,1)}%</td>"
        f"<td class='nw'>{round(r.grounding_score*100,1)}%</td>"
        f"<td>{html.escape(r.error or r.response_preview)}</td></tr>"
        for r in results
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>FETO-Eval Benchmark Report</title>
<style>
body{{font-family:-apple-system,Segoe UI,Inter,sans-serif;background:#f7f7f8;color:#111113;margin:0;padding:32px;}}
.wrap{{max-width:1080px;margin:0 auto;}}
.card{{background:#fff;border:1px solid #e4e4e7;border-radius:12px;padding:20px;margin-bottom:18px;}}
h1{{font-size:22px;margin:0 0 6px;}} p{{color:#52525b;margin:0;font-size:13px;}}
table{{width:100%;border-collapse:collapse;font-size:12.5px;margin-top:12px;}}
th,td{{padding:9px 10px;border-bottom:1px solid #e4e4e7;text-align:left;vertical-align:top;}}
th{{background:#f7f7f8;color:#52525b;font-size:11px;text-transform:uppercase;white-space:nowrap;}}
td.nw{{white-space:nowrap;}}
code{{font-family:Consolas,monospace;font-size:11.5px;}}
</style></head><body><div class="wrap">
<div class="card" style="display:flex;justify-content:space-between;align-items:center;gap:12px;">
<div><h1 id="rTitle">FETO-Eval — LLM &amp; RAG Benchmark Report</h1>
<p id="rSub">Fast · Engineered · Turnkey · Orchestrated — Side-by-side latency, accuracy, grounding &amp; hallucination risk.</p></div>
<button id="langBtn" type="button" style="cursor:pointer;border:1px solid #e4e4e7;background:#fff;padding:7px 14px;border-radius:8px;font-weight:600;">عربي</button>
</div>
<div class="card"><h2 id="sHdr">Provider Summary</h2><table><thead><tr>
<th>Provider</th><th>Model</th><th>Pass</th><th>Avg Latency</th><th>tok/s</th>
<th>Accuracy</th><th>Grounding</th><th>Halluc. Risk</th><th>Cost</th></tr></thead><tbody>{rows}</tbody></table></div>
<div class="card"><h2 id="dHdr">Per-Case Results</h2><table><thead><tr>
<th>Case</th><th>Provider</th><th>Latency</th><th>Accuracy</th><th>Grounding</th><th>Output / Error</th>
</tr></thead><tbody>{detail_rows}</tbody></table></div>
<script>
const L={{en:{{dir:'ltr',b:'عربي',t:'FETO-Eval — LLM & RAG Benchmark Report',s:'Fast · Engineered · Turnkey · Orchestrated — Side-by-side latency, accuracy, grounding & hallucination risk.',sh:'Provider Summary',dh:'Per-Case Results'}},
ar:{{dir:'rtl',b:'EN',t:'FETO-Eval — تقرير مقارنة نماذج AI و RAG',s:'مقارنة عملية للسرعة والدقة والـ Grounding واحتمالية الهلوسة (عربي / إنجليزي).',sh:'ملخص المزوّدين',dh:'نتائج كل اختبار'}}}};
let cur='en';document.getElementById('langBtn').onclick=()=>{{cur=cur==='en'?'ar':'en';const x=L[cur];document.documentElement.dir=x.dir;document.getElementById('langBtn').textContent=x.b;document.getElementById('rTitle').textContent=x.t;document.getElementById('rSub').textContent=x.s;document.getElementById('sHdr').textContent=x.sh;document.getElementById('dHdr').textContent=x.dh;}};
</script>
</div></body></html>"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="feto-eval",
        description="Compare Gemini, Groq, and local Ollama on RAG accuracy, latency, grounding & cost.",
    )
    parser.add_argument("--suite", default="benchmarks/sample_suite.json", help="Path to JSON benchmark suite.")
    parser.add_argument("--providers", default="gemini,groq,ollama", help="Comma-separated providers.")
    parser.add_argument("--demo", action="store_true", help="Run deterministic offline demo (no API keys needed).")
    parser.add_argument("--json", dest="json_out", help="Write full results JSON to this path.")
    parser.add_argument("--html", dest="html_out", help="Write standalone HTML report to this path.")
    args = parser.parse_args(argv)

    suite_path = Path(args.suite)
    if not suite_path.exists():
        print(f"Error: benchmark suite not found: {suite_path}")
        return 1

    cases = json.loads(suite_path.read_text(encoding="utf-8"))
    providers = [p.strip().lower() for p in args.providers.split(",") if p.strip()]
    results = run_benchmark(cases, providers, demo=args.demo)
    summary = summarize(results)

    print("\nFETO-Eval Benchmark Summary" + (" [DEMO MODE]" if args.demo else ""))
    print(format_table(summary))
    print()

    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps({"summary": summary, "results": [asdict(r) for r in results]}, indent=2),
            encoding="utf-8",
        )
        print(f"Saved JSON report -> {args.json_out}")

    if args.html_out:
        Path(args.html_out).write_text(render_html_report(summary, results), encoding="utf-8")
        print(f"Saved HTML report -> {args.html_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
