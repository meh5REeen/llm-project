# Stage 2 · Kaggle Free or Colab

Use the existing private Kaggle_CPT.zip. Keep the notebook private, enable internet and use a fresh GPU session for each run. On Colab put the archive in My Drive. The two historical notebooks in notebooks/ are frozen copies from commits 26880de and a4890cd.

| Standalone notebook | Urdu | English |
|---|---:|---:|
| 03_CPT_30M_70_30.ipynb | 21M | 9M |
| 04_CPT_30M_75_25.ipynb | 22.5M | 7.5M |
| 05_CPT_30M_80_20.ipynb | 24M | 6M |

Run All once per notebook. Leave RESUME unset for a new experiment. All start from the same base revision as the pilot. One GPU performs 7,325 updates. Monitor the same 32,768-token prefix per language every 250 updates. The last step is followed by full validation with LoRA disabled and enabled. Wait for the ZIP. Download it before stopping and keep weights and optimizer states private.

Report full_validation.json for the formal comparison. Use metrics.json and loss.png for learning curves. The pilot used a shorter validation sample with a forced EOS and should be reported separately.

The 30M sampler takes nested prefixes per language from the same shuffled 75_25.csv pool, which has enough of both languages for all three budgets. The filename identifies the pool. The experiment ratio sets the exact token quotas. This limits changes to document selection between runs. Training data excludes the test set.

The latest resume.pt is replaced at each evaluation. Session files are temporary. For planned pauses set STOP_AFTER to an absolute step and save the output. To continue attach that private output, point RESUME at your own resume.pt, clear STOP_AFTER and retain the configuration.

Run python3 stage2/notebook.py to regenerate only notebooks 03–05. Test with python stage2/test_cpt.py using the notebook dependencies and PyTorch. If needed, rebuild the archive with python3 stage2/package.py ../data ../Kaggle_CPT.zip using Python 3.11+ and an unused destination.

## Training details

- The loader includes EOS in each document allocation, clips only the last selected document per language to meet the budget and packs across documents. Each window scores up to 512 targets and carries one context token. Updates accumulate eight windows. The first token has no preceding context.
- FP16 frozen base, FP32 rank-16 LoRA, alpha 32, zero dropout, attention and MLP projections, AdamW with fixed learning rate 0.0001 and weight decay 0.01. Baseline and adapted perplexities use token-weighted next-token cross-entropy separately per language. Inspect Urdu improvement alongside English degradation. Keep the final test set sealed.

## 30M results and Stage 3 handoff

Run `MPLBACKEND=Agg python stage2/compare.py` with matplotlib from the repo root to reproduce the [table](../reports/stage2/comparison.csv) and [monitoring curves](../reports/stage2/validation_curves.png). Each run used seed 42, Qwen/Qwen2.5-0.5B revision `060db6499f32faf8b98477b0a26969ef7d8b9987`, 7,325 updates and identical settings apart from language mix. C resumed at step 250. Full validation covers 4,237,457 Urdu and 1,419,266 English tokens. Lower perplexity is better.

| Urdu / English | Urdu PPL | English PPL | Equal-weight mean loss |
|---|---:|---:|---:|
| Base | 17.217 | 16.716 | 2.8311 |
| 70/30 | 6.444 | 17.162 | 2.3529 |
| 75/25 | 6.450 | 17.228 | 2.3553 |
| 80/20 | 6.304 | 17.346 | 2.3473 |

All mixes improved Urdu text prediction over the base. English perplexity worsened as Urdu share increased. Urdu improvement was not monotonic. The 75% run was slightly worse than 70% in both languages. Only one seed was used per mix. Perplexity alone cannot establish conversational fluency or instruction quality.

Select C (80/20) using a post-run criterion that gives each language equal weight in mean validation cross-entropy. It scored marginally best overall, lowering Urdu perplexity by 63.4% relative to base while increasing English perplexity by 3.8%. A retained English best. Test data remains reserved for final evaluation.

For Stage 3 load the exact base revision above and apply the private C adapter with PEFT. Merge it into the base in floating point before attaching a fresh SFT LoRA. Use the same SFT settings and data for direct SFT on the original base. The CPT adapter SHA-256 is `fb69f63768efd61857bbd64d5c90e3e9bc4cd4e0bda130e9634ff5859c0f6c97`.
