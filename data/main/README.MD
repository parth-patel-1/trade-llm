# AI-trade — Main Data & Workflow

This directory contains the primary datasets, scripts, and submodules used for news-driven trading research and simulation.

## Contents

- `0_data/` — Spreadsheets and datasets used across notebooks and scripts.
- `1_news_fetch.py` — Script for fetching news data (see source for details).
- `2_topic_classification.ipynb` — Notebook for topic classification experiments.
- `3_news_summarization.py` — Script for generating news summaries.
- `4_daily_news_sentiment_prediction.ipynb` — Notebook for daily news sentiment prediction.
- `5_simulation_inference/` — Simulation/backtesting utilities and app. See its `README.md` for usage and requirements.
- `6_finetuning/` — LLM fine-tuning utilities. See its `README.md` for setup and training recipes.
- `7_finetuned_inference/` — Contains scripts and workflows for performing inference with a fine-tuned model using vLLM. 

## Typical Workflow

1. Fetch or prepare raw data in `0_data/`.
2. Explore/clean/classify with the provided notebooks and scripts.
3. Summarize and generate sentiment features as needed.
4. Run simulations/backtests under `5_simulation_inference/`.
5. Fine-tune models under `6_finetuning/`.
6. Serve finetuned model under `7_finetuned_inference`

## Quick Pointers

- Simulation/backtesting: `5_simulation_inference/README.md`
- Fine-tuning setup: `6_finetuning/README.md`

## Notes

- Data files under `0_data/` are used as inputs/outputs for experiments. Review individual scripts/notebooks for exact read/write locations.


