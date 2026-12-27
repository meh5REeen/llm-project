# Urdu–English adaptation of Qwen2.5-0.5B

This project studies how English replay affects Urdu language modeling and whether continual pre-training (CPT) helps a compact model follow bilingual instructions. Three LoRA runs vary the Urdu share at a fixed budget of 30 million tokens each. Two supervised fine-tuning (SFT) runs compare the original base model with the selected 80/20 checkpoint.

[Model adapters on Hugging Face](https://huggingface.co/QuraTulAin2003/Qwen2.5-0.5B-Urdu-English) (private) · [Base model](https://huggingface.co/Qwen/Qwen2.5-0.5B) · [Evaluation and failure analysis](reports/stage4/failure_analysis.md)

## Results

Lower perplexity (PPL) indicates better text prediction. Higher judge scores indicate better instruction following.

| Model | Urdu test PPL | English test PPL | Mean judge score / 5 |
|---|---:|---:|---:|
| Base | 17.134 | 16.408 | 2.5275 |
| Official Instruct | 18.530 | 17.432 | 2.9000 |
| Direct SFT | 13.748 | 17.468 | 2.7450 |
| CPT (80/20) | 6.274 | 17.073 | Unscored |
| CPT + SFT | 7.814 | 17.887 | 2.9225 |

The [validation comparison](reports/stage2/comparison.csv) favored 80/20 on mean language loss. On separate test text, CPT reduced Urdu PPL by 63.4% and raised English PPL by 4.1% relative to base.

Across 100 bilingual prompts, CPT + SFT scored 0.1775 points above direct SFT. The [paired 95% interval](reports/stage4/cpt_sft_minus_direct.json) spans −0.005 to +0.3625, so the advantage is uncertain. Both SFT models reached the 128-token limit on every prompt. The [separate decoding study](reports/stage4/decoding_summary.json) tested forced boundaries for short answers. Factual errors persisted.

## Reproduce the experiments

Use private Kaggle or Colab sessions with GPU access for training. Follow the setup cells in each notebook. Download outputs before ending a session. Authorized access to the data is required for full reproduction. The published metrics and plots can be inspected without the private files.

| Stage | Procedure | Evidence |
|---|---|---|
| [1. Data preparation](docs/STAGE1.md) | Verify the six splits and generate the token mixture plans. | [Release manifest](reports/stage1/manifest.json) |
| [2. CPT](stage2/README.md) | Run the smoke test and pilot, then notebooks 03–05 independently from the same base. Compare 70/30, 75/25 and 80/20 on full validation. | [Loss curves](reports/stage2/validation_curves.png) |
| [3. SFT](stage3/README.md) | Run the SFT notebook twice with the same data and settings. Leave CPT_ADAPTER unset for direct SFT and supply the 80/20 adapter for the second run. | [Direct](reports/stage3/direct/) and [after CPT](reports/stage3/cpt/) |
| [4. Evaluation](stage4/README.md) | Run jobs 01–03 independently, then judge all outputs with 04 and analyze with 05. Job 06 is a separate diagnostic. | [Judge scores](reports/stage4/scores.csv) and [test PPL](reports/stage4/perplexity.csv) |

## Load the adapters

Download the private model repository with its folder structure intact. Each folder contains `adapter_config.json` and `adapter_model.safetensors`. Start from `Qwen/Qwen2.5-0.5B` revision `060db6499f32faf8b98477b0a26969ef7d8b9987`.

- **Direct SFT** — Load `direct/` on a fresh base.
- **CPT only** — Load `cpt/` on a fresh base.
- **CPT + SFT** — Merge `cpt/` into the base in float32 with PEFT’s `merge_and_unload()`, then load `cpt_sft/` on the merged model. Loading the second adapter alone skips the Urdu adaptation.

Keep raw datasets, weights, checkpoints, credentials and generated responses outside Git. Share access to the private model separately with authorized reviewers.

## Local setup and CPU checks

Run from the repository root with Python 3.11 on a platform with PyTorch 2.6 or newer. The Stage 3 trainer calls `torch.amp.GradScaler`, which is unavailable in PyTorch 2.2.2 on Intel macOS. Use Linux or the hosted notebooks for training on that setup. For a local GPU run of the 4-bit judge, also install `bitsandbytes>=0.48,<0.50` in a compatible CUDA environment.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
export MPLBACKEND=Agg USE_TF=0
python -m pip install -r requirements.txt
python data_collection/test_stage1.py
python stage2/test_cpt.py
python stage3/test_sft.py
```

The Stage 4 checks also require private inputs one directory above the repository: `Stage4_Eval.zip`, `Stage4_CPT.zip`, `Stage4_Decoding.zip` and `data/sft/final/{train,val}.jsonl`. See the [packaging instructions](stage4/README.md). Download the public base tokenizer outside Git.

```sh
curl -fLsS https://huggingface.co/Qwen/Qwen2.5-0.5B/resolve/060db6499f32faf8b98477b0a26969ef7d8b9987/tokenizer.json -o ../qwen-tokenizer.json
python stage4/test_stage4.py ../qwen-tokenizer.json
python stage4/test_decoding.py ../qwen-tokenizer.json
```

## Verify the private release

This project adapts the small open model **Qwen2.5-0.5B** to Urdu while keeping its English. It has four stages: data curation, LoRA continued pretraining (CPT), LoRA instruction tuning (SFT) and a held-out bilingual evaluation. A Streamlit app demonstrates bilingual chat with the final model.

The original release used Python 3.13.7. The default local data directory is a sibling of this repository. Override DATA for other layouts.

```sh
DATA="${DATA:-../data}"
python3 data_collection/verify_stage1.py "$DATA" --plans "$DATA/ratio_plans"
```

## Rebuild a separate copy

Use the original private archive or the preserved input snapshot. Avoid extracting the archive over a published release. The build requires only tokenizers and the public Qwen tokenizer JSON, no model weights. The script checks its SHA-256. The historical collection environment used Transformers 4.55.4 and huggingface-hub 0.34.4.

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
