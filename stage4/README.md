# Stage 4 · Bilingual evaluation

Keep Kaggle datasets, outputs and notebooks private. Use one new notebook per job. Attach only the indicated inputs. Kaggle may expand ZIPs. Attach either the ZIP or its contents once. Use Internet and one T4 for jobs 01–04, CPU for 05. Colab accepts the same files under My Drive/Stage4/<job>/ using the job name in the table.

| Job | Inputs | Output |
|---|---|---|
| 01 baselines | Stage4_Eval.zip | stage4_baselines.zip |
| 02 direct | Stage4_Eval.zip + direct SFT best adapter | stage4_direct.zip |
| 03 adapted | Stage4_Eval.zip + Stage4_CPT.zip + CPT-trained SFT best adapter | stage4_adapted.zip |
| 04 judge | Stage4_Eval.zip + the three result ZIPs from 01–03 | stage4_judge.zip |
| 05 analysis | stage4_judge.zip only | stage4_analysis.zip |

Request the **adapter/** folder from each Stage 3 run, containing adapter_config.json and adapter_model.safetensors. Keep the two folders separate. Use the best validation adapter consistently. Verify provenance with the teammate before uploading, since the two SFT adapters have similar metadata. Job 03 merges the verified Stage 2 80/20 adapter into the base before the SFT adapter. No model is trained in this stage. Save outputs before ending sessions. Rerunning in the same output folder can resume saved records. Start fresh if changing the protocol.

## Protocol

- The 100 original prompts form 50 paired topics. Each response language has 20 QA, 15 single-sentence summaries and 15 translations into that language. Freeze the benchmark before generating responses. References are examples, not exact-match requirements. Local tests check normalized full prompts against SFT training and validation, not semantic or upstream pretraining overlap.
- All four assistants receive the same user-only ChatML wrapper, greedy decoding and a 128-token limit. The base has no instruction tuning. ChatML may disadvantage it. Inspect termination rates. Translation uses target language for grouping. Do not tune on test outputs.
- Evaluate the original base, official Instruct, direct SFT, CPT alone and CPT + SFT on the identical Stage 1 held-out Urdu and English corpus. Use the pinned base tokenizer, one EOS per document, seed 42, 513-token windows with one shared context token, and exp(total negative log likelihood / scored targets). Only the first token per language is unscored. CPT alone is a perplexity control. Keep test metrics separate from Stage 2 validation and assistant-only Stage 3 losses.
- Judge each answer independently in shuffled order without showing model identity. Qwen2.5-7B-Instruct runs locally in 4-bit on the GPU. Each criterion gets the highest-logit digit from 1–5. Empty responses get 1. Average the four criteria equally. This judge shares the model family and can exhibit biases. Check a balanced sample manually with a bilingual reviewer.
- Job 05 exports model/task/language scores, test perplexities, a chart, all responses, and the lowest-rated example in each model/task/language group for review. Inspect the flagged responses and record actual errors, including hallucination, code switching and omissions. Use the paired CPT + SFT minus direct SFT mean, wins/ties/losses and a 95% bootstrap interval resampling 50 topic pairs. This interval reflects prompt variability, not training seeds or judge bias. A result spanning zero is inconclusive.

## Reproduction

From this directory run python3 benchmark.py, python3 package.py and python3 notebooks.py. The package script expects the private Stage 1 data and Stage3_CPT_80_20_adapter.zip in the parent of the repository. It puts both upload ZIPs there. Keep adapters and licensed text out of Git. Local checks use Python 3.11, CPU PyTorch, matplotlib and notebook dependencies. Run python3.11 test_stage4.py /path/to/base/tokenizer.json with the published Qwen base tokenizer. Offline tests use a random tiny model and synthetic ratings. No benchmark results are bundled.
