# CLAUDE.md

This file guides Claude Code (claude.ai/code) when working in this repo.

## What this is

A benchmarking dashboard that runs LLM agents (OpenAI, Anthropic, Groq/Ollama) against the GAIA benchmark and compares accuracy, latency, tool usage, and token cost.

## Running it

- Benchmark: `python runner.py --model <openai|anthropic|ollama|grok> --limit N` (results saved to `results/`)
- Dashboard: `streamlit run dashboard.py`
- There is no separate test suite — `runner.py` against a small `--limit` is the smoke test.

## Rules

- Never commit secrets. API keys live in `.env` (gitignored); only `.env.example` is tracked.
- Don't commit raw files under `results/` that contain prompts/outputs from a real run unless asked.
