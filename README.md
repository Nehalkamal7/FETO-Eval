# FETO-Eval — LLM & RAG Benchmark CLI

> **Part of the FETO Ecosystem** — *Fast execution · Engineered foundations · Turnkey delivery · Orchestrated workflows*

Zero-dependency Python CLI to benchmark **Gemini**, **Groq**, and local **Ollama** side-by-side across **Latency (`ms`)**, **Throughput (`tok/s`)**, **Accuracy (`%`)**, **Grounding (`%`)**, **Hallucination Risk (`%`)**, and **Estimated Cost (`$`)** — with clean terminal tables, JSON exports, and standalone HTML reports.

## Preview

![FETO-Eval HTML Report](docs/screenshot.png)

## Quick Start (Zero Dependencies)

```bash
# Instant offline demo (no API keys required)
python -m feto_eval.cli --demo --html report.html --json results.json

# Or install as a CLI command
pip install -e .
feto-eval --demo
```

## Live Benchmarking (Free Tiers Supported)

```bash
# Set any subset of free provider keys:
export GEMINI_API_KEY="your-key"
export GROQ_API_KEY="your-key"
# Local Ollama uses http://localhost:11434 automatically

feto-eval --suite benchmarks/sample_suite.json --providers gemini,groq,ollama --html report.html
```

## Run Tests

```bash
pytest -q
```
