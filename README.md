# Bilingual Urdu–English Adaptation of Qwen2.5-0.5B

This project adapts the small open model **Qwen2.5-0.5B** to Urdu while keeping its English. It has four stages: data curation, LoRA continued pretraining (CPT), LoRA instruction tuning (SFT) and a held-out bilingual evaluation. A Streamlit app demonstrates bilingual chat with the final model.

The main research question: **does Urdu continued pretraining before instruction tuning improve a small model's bilingual assistant behaviour?**

<p align="center"><img src="reports/stage4/comparison.png" alt="Judge scores and held-out perplexity for each model" width="720"></p>

## Key results

Evaluated on the sealed Stage 1 test split and a frozen benchmark of 100 prompts (50 Urdu, 50 English).

| Model | Judge score / 5 | Urdu answers | English answers | Urdu test PPL ↓ | English test PPL ↓ |
|---|---:|---:|---:|---:|---:|
| Base Qwen2.5-0.5B | 2.53 | 2.34 | 2.72 | 17.13 | 16.41 |
| Official Qwen2.5-0.5B-Instruct | 2.90 | 2.21 | 3.59 | 18.53 | 17.43 |
| Direct SFT | 2.75 | 2.59 | 2.91 | 13.75 | 17.47 |
| CPT alone | — | — | — | **6.27** | 17.07 |
| **CPT + SFT (final)** | **2.92** | 2.57 | 3.28 | 7.81 | 17.89 |

- **CPT works for Urdu language modelling.** The 80/20 CPT adapter lowered held-out Urdu perplexity by 63% (17.1 → 6.3). English perplexity rose by 4%.
- **The gain in instruction following is inconclusive.** CPT + SFT scored 0.18 points above direct SFT (32 wins, 38 ties, 30 losses). The 95% paired bootstrap interval, −0.005 to +0.36, includes zero. The improvement came from English answers. Urdu answers stayed about the same.
- **Neither SFT model learned to stop.** All 200 SFT answers reached the 128-token limit, and many repeat themselves. The demo uses a stopping rule to work around this, and says so.

Full analysis, including 24 reviewed failures: [reports/stage4/failure_analysis.md](reports/stage4/failure_analysis.md).

## Pipeline

```
Stage 1  Data curation      578M-token Urdu/English CPT corpus · 51K bilingual SFT examples
   │
Stage 2  Continued pretraining   LoRA r16 on 30M tokens · three mixes: 70/30, 75/25, 80/20 → 80/20 selected
   │
Stage 3  Instruction tuning      LoRA r16 SFT, 2 epochs · on the base (direct) and on base + CPT
   │
Stage 4  Evaluation              test perplexity · 100-prompt benchmark judged by Qwen2.5-7B-Instruct
   │
Demo     Streamlit chat app      base → merge CPT adapter → merge SFT adapter
```

| Stage | What it does | Documentation |
|---|---|---|
| 1 · Data | Cleans, deduplicates and splits the corpora; checks for train/test overlap; publishes a checksummed manifest | [docs/STAGE1.md](docs/STAGE1.md) |
| 2 · CPT | Trains a LoRA adapter on Urdu text mixed with English replay; compares three language mixes | [stage2/README.md](stage2/README.md) |
| 3 · SFT | Instruction-tunes the base and the CPT model with identical settings | [stage3/README.md](stage3/README.md) |
| 4 · Evaluation | Measures perplexity, generates benchmark answers, judges them and analyses the paired difference | [stage4/README.md](stage4/README.md) |
| Demo | Bilingual chat interface for the final model | [demo/README.md](demo/README.md) |

## Data

| Split | Records | Urdu tokens | English tokens |
|---|---:|---:|---:|
| CPT train | 440,698 | 425.2M | 141.6M |
| CPT validation | 4,422 | 4.2M | 1.4M |
| CPT test | 4,617 | 4.5M | 1.5M |
| SFT train | 45,969 | 3.6M | 6.2M |
| SFT validation | 2,542 | 0.19M | 0.34M |
| SFT test | 2,543 | 0.19M | 0.34M |

- **Urdu text:** news and reference sources including Jang, Independent Urdu, Express, UFAL, Urdu Wikipedia and Makhzan.
- **English replay:** FineWeb-Edu, to limit forgetting of English.
- **Instructions:** `large-traversaal/urdu-instruct` and XL-Sum Urdu for Urdu; Dolly and UltraChat for English. Tasks cover QA, translation, summarization, reasoning, generation, classification and sentiment.

Token counts use the Qwen tokenizer. Checksums and per-task counts are in the [release manifest](reports/stage1/manifest.json). Several sources have share-alike, noncommercial or redistribution limits, so the data is not in this repository.

## Training setup

| | Stage 2 · CPT | Stage 3 · SFT |
|---|---|---|
| Base | `Qwen/Qwen2.5-0.5B` @ `060db64` | same, or base with the CPT adapter merged in |
| Method | LoRA r16, α32, dropout 0 | LoRA r16, α32, dropout 0.05 |
| Target modules | all attention and MLP projections | all attention and MLP projections |
| Data | 30M tokens (24M Urdu, 6M English) | 45,969 single-turn chats in ChatML |
| Optimiser | AdamW, constant LR 1e-4 | AdamW, LR 2e-4, 5% warmup, cosine decay |
| Schedule | 7,325 updates | 2 epochs, 2,874 updates, 32 examples per update |
| Hardware | 1 × T4 (Kaggle / Colab) | 1 × T4, about 3.3 hours per run |

All runs use seed 42 and a pinned model revision. The SFT loss covers only the assistant reply.

## Live demo

A Streamlit chat app for the final CPT + SFT model. It handles Urdu and English input, shows Urdu right to left, and includes the evaluation results.

```powershell
python -m venv demo\.venv
demo\.venv\Scripts\python -m pip install -r demo\requirements.txt
# copy Stage4_CPT.zip and cpt_sft_adapter.zip into demo\adapters\
demo\.venv\Scripts\python -m streamlit run demo\app.py
```

Then open http://localhost:8501. It runs on CPU. The first start downloads the base model (about 1 GB) into `demo/.cache/`. The app checks each adapter's SHA-256 before loading it.

**Answer styles in the app**

| Style | Behaviour |
|---|---|
| Short answer (default) | Blocks repetition and forces a stop at the first sentence end |
| Longer answer | Blocks repetition and runs to the token limit |
| Raw greedy | The decoding used in the evaluation, with no help |

The model answers each question on its own, because it was trained on single question–answer pairs. See [demo/README.md](demo/README.md) for a suggested walkthrough.

## Repository layout

```
├── data_collection/   Stage 1 build, overlap checks and verification scripts
├── docs/              Stage 1 dataset card
├── stage2/            CPT training code, tests and Kaggle/Colab notebooks
├── stage3/            SFT training code, tests and notebook
├── stage4/            Benchmark, evaluation, judging, analysis and decoding diagnostic
├── demo/              Streamlit bilingual chat app
├── reports/           Metrics, plots and analysis for every stage
└── requirements.txt   Pinned packages for the Stage 1 collection tools
```

Not in Git: the data (`data/`, `data.zip`), adapter weights, `demo/adapters/` and all virtual environments. Keep them private.

## Reproducing

Each stage's README gives exact commands. Training and evaluation notebooks are designed for a single free T4 GPU on Kaggle or Colab.

### Verify or rebuild the Stage 1 data

Use Python 3.13. The data directory defaults to a sibling of this repository. Set `DATA` for other layouts.

```sh
DATA="${DATA:-../data}"
python3 data_collection/verify_stage1.py "$DATA" --plans "$DATA/ratio_plans"
```

To rebuild a separate copy from the private original archive (needs only `tokenizers` and the public Qwen tokenizer; the script checks its SHA-256):

```sh
python3 -m pip install tokenizers==0.21.4
curl -fLsS https://huggingface.co/Qwen/Qwen2.5-0.5B/resolve/main/tokenizer.json -o "$DATA/tokenizer.json"
python3 data_collection/stage1.py "$DATA/stage1_original" "$DATA/rebuilt" "$DATA/tokenizer.json"
python3 data_collection/check_tokens.py "$DATA/rebuilt" "$DATA/tokenizer.json" "$DATA/recount.json"
python3 data_collection/sft/reverse_overlap.py "$DATA/rebuilt"
python3 data_collection/ratio_plan.py "$DATA/rebuilt/mixed_cpt/train.jsonl" "$DATA/rebuilt/ratio_plans"
python3 data_collection/verify_stage1.py "$DATA/rebuilt" --archive ../data.zip --plans "$DATA/rebuilt/ratio_plans"
```

The output directory must be new. A clean reverse-overlap check prints an empty list.

### Tests

These run offline on CPU with tiny random models.

```sh
python data_collection/test_stage1.py
python stage2/test_cpt.py
python stage3/test_sft.py
python stage4/test_stage4.py /path/to/qwen/tokenizer.json
python stage4/test_decoding.py /path/to/qwen/tokenizer.json
```

## Limitations

- **Small model.** At 0.5B parameters, answers are often factually wrong, especially open questions in Urdu. Translation was the weakest task for both SFT models.
- **No natural stopping.** The SFT models rarely produce an end token. The demo's sentence stop hides this and can cut answers short, for example at a decimal point.
- **Single-turn only.** The training data contains no multi-turn conversations.
- **Evaluation limits.** One automated judge from the same model family, one training seed per setting, one decoding policy and a 100-prompt benchmark. No human bilingual review has been done yet.

Treat the model as a research prototype, not a production assistant.

## Acknowledgements

Built on [Qwen2.5](https://huggingface.co/Qwen/Qwen2.5-0.5B) and trained with [PEFT](https://github.com/huggingface/peft) and [Transformers](https://github.com/huggingface/transformers). Datasets: FineWeb-Edu, urdu-instruct (large-traversaal), XL-Sum (csebuetnlp), Dolly (Databricks) and UltraChat (HuggingFaceH4), plus the Urdu sources listed in the [data card](reports/cpt/urdu_corpus/DATA_CARD.md). Each dataset keeps its own licence.
