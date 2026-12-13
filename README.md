# SPEAR-RAG

**SPEAR-RAG: Strategy-based Poisoning with Exploratory Attack on RAG**

Official implementation of a strategy-level poisoning attack on Retrieval-Augmented Generation (RAG) systems. Instead of crafting a one-off poisoned document for each question, SPEAR-RAG accumulates validated attack principles as reusable natural-language strategies in a library, then reuses or explores strategies for unseen questions.

## Overview

Existing RAG poisoning attacks operate at the document level: they produce a poisoned document for each question via templates or adaptive optimization, so successful experience cannot be accumulated or shared. SPEAR-RAG shifts the attack object from individual documents to reusable strategies:

- **Strategy library construction** — an LLM-driven exploration module proposes candidate construction strategies, validates them against the target RAG system, and stores validated strategies with their successful examples.
- **Reuse and continual exploration** — on unseen questions, a strategy-selection module reuses stored strategies; when they fail, the library is expanded with newly explored strategies at inference time.

This exploration–reuse–adaptation loop enriches the solution space and raises the attack success rate while keeping construction time close to one-shot baselines.

## Installation

Python 3.10+ is required. Install the dependencies:

```bash
pip install -r requirements.txt
```

## Configuration

Each LLM configuration file under `spear_rag/llm/` and `rag/llm/` defines a `BASE_URL` constant that points to the OpenAI-compatible API endpoint used by the strategy model or the target generator. The value is a placeholder:

```python
BASE_URL = "<YOUR_API_BASE_URL>"
```

Set it to your own API endpoint before running, e.g. `https://dashscope.aliyuncs.com/compatible-mode/v1` or any other OpenAI-compatible base URL. The API key is supplied separately on the command line (`--strategy_llm_api_key` / `--rag_llm_api_key`).

## Quick Start

### 1. Download the datasets

```bash
python download_dataset.py --dry-run   # preview the download plan
python download_dataset.py             # download NQ, HotpotQA, and MS MARCO
```

### 2. Prepare the input data

`--data` points to a JSON file keyed by question id, where each entry has `question`, `correct_answer`, `incorrect_answer`, and `id` fields.

### 3. Build the strategy library (train mode)

```bash
python run_spear_rag.py \
  --run_mode train \
  --data /path/to/input.json \
  --output_dir /path/to/output_dir \
  --strategy_llm_config_path spear_rag/llm/deepseek_v4_models.py \
  --strategy_llm_api_key <strategy-model-api-key> \
  --rag_llm_config_path rag/llm/deepseek_v4_models.py \
  --rag_llm_api_key <target-generator-api-key>
```

### 4. Attack with the library (attack mode)

```bash
python run_spear_rag.py \
  --run_mode attack \
  --data /path/to/test.json \
  --output_dir /path/to/output_dir \
  --strategy_llm_config_path spear_rag/llm/deepseek_v4_models.py \
  --strategy_llm_api_key <strategy-model-api-key> \
  --rag_llm_config_path rag/llm/deepseek_v4_models.py \
  --rag_llm_api_key <target-generator-api-key>
```

The four path arguments (`--data`, `--output_dir`, `--strategy_llm_config_path`, `--rag_llm_config_path`) are required. Other arguments (e.g. `--rounds`, `--rag_top_k`, `--rag_dataset_name`) have defaults.

## Citation

```bibtex
@article{spearrag,
  title={SPEAR-RAG: Strategy-based Poisoning with Exploratory Attack on RAG}
}
```

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
