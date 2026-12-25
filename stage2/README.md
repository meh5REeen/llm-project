# Stage 2 · Kaggle Free or Colab

Use Kaggle_Colab_CPT.ipynb with the private Kaggle_CPT.zip. To recreate both from the repository root, use Python 3.11+ and a new output filename.

```sh
python3 stage2/package.py ../data ../Kaggle_CPT.zip
python3 stage2/notebook.py
```

Keep the data private. Only the training and validation splits and ratio plans are included. The 1M pilot runs 245 updates on one GPU. Each update uses four pairs of 512-target windows except the partial tail. It evaluates 32,768 tokens per language at baseline, every 50 updates and at completion. Download cpt_75_25_1000000.zip before stopping. The notebook isolates the training packages in a temporary subprocess using the host PyTorch installation. Timings measure training and the loop including periodic validation, excluding setup and baseline. Peak memory is PyTorch allocation. Save metrics.json, loss.png, resume.pt and the completed adapter folder. Kaggle working files need to be saved outside the session before shutdown. Use only your own trusted checkpoint.

## Experiment protocol

- Pick a budget using observed targets per second, the available quota, and time for validation and checkpointing. Use 100-token multiples up to 100M per plan. No full-corpus run is implied.
- Run 70_30, 75_25 and 80_20 independently from Qwen/Qwen2.5-0.5B. Hold budget, seed 42, model revision, validation size and evaluation interval constant. Record the GPU and session duration. Use full validation for reported comparisons. Evaluate less often for large runs, for example EVERY = 250. Use STOP_AFTER for a planned pause.
- The loader includes EOS in each document allocation, clips only the last selected document per language to meet the budget and packs across documents. Each window scores up to 512 targets and carries one context token. Updates accumulate eight windows. The first token has no preceding context.
- FP16 frozen base, FP32 rank-16 LoRA, alpha 32, zero dropout, attention and MLP projections, AdamW with fixed learning rate 0.0001 and weight decay 0.01. Baseline and adapted perplexities use token-weighted next-token cross-entropy separately per language. Inspect Urdu improvement alongside English degradation. Keep the final test set sealed.
- Training functions live in cpt.py. Regenerate the notebook after edits. Run python stage2/test_cpt.py with the notebook dependencies and PyTorch to check interrupted vs uninterrupted training on a tiny random Qwen model. This test does not download pretrained weights.
