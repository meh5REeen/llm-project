# Stage 3 · SFT on Kaggle Free or Colab

LoRA SFT of `Qwen/Qwen2.5-0.5B` (pinned to the Stage 2 revision) on `data/sft/final`, from the base model or from a CPT adapter.

## Run on Kaggle
1. Extract the data archive. Create a **private** Kaggle dataset from `data/sft/final/train.jsonl` and `val.jsonl`. `test.jsonl` is not needed; leave it out to keep it sealed.
2. Import `notebooks/03_sft.ipynb`, attach the dataset, choose GPU T4, enable Internet.
3. **Save Version > Save & Run All**. The smoke test runs first, then the full run.
4. Download `sft_direct_results.zip` from the version output.

The notebook checks both files against the hashes in `reports/stage1/manifest.json`.

To resume, attach the earlier output, set `RESUME` to its `resume.pt` and keep every other setting. The log prints an estimate of the time left. Dropout randomness is not restored, so a resumed run is close to, but not bitwise equal to, an uninterrupted one.

## Later: CPT + SFT
Attach the best Stage 2 run and set `CPT_ADAPTER` to its `adapter` folder. The adapter is merged into the base and a fresh SFT LoRA is added with the same seed, data and settings. Outputs go to `sft_cpt`.

The saved SFT adapter then sits **on top of the merged CPT model**. For evaluation or the demo, load base, merge the CPT adapter, then load the SFT adapter. Loading it straight onto the base gives wrong results.

## Settings
ChatML without a system message. Loss covers only the assistant reply and `<|im_end|>`. Examples over 2048 tokens are dropped (never truncated) and counted in `data_report.json`. LoRA r16, alpha 32, dropout 0.05, attention and MLP projections. AdamW 2e-4, 5% warmup then cosine, 2 epochs, 32 examples per update. FP16 base, FP32 LoRA.

## Outputs
`adapter/` (lowest mean of Urdu and English validation loss, with tokenizer and chat template), `adapter_final/`, `metrics.json`, `history.csv`, `loss.png`, `perplexity.png`, `samples.json`, `data_report.json`, `run_config.json`.

Stop generation at `<|im_end|>`. Validation perplexity here covers assistant tokens in chat format. It is not the Stage 4 Urdu corpus perplexity, so do not compare the two.

## Tests
`python stage3/test_sft.py` (CPU, tiny random model, no download). After editing `sft.py`, run `python stage3/notebook.py`.
