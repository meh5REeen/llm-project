# Stage 4 results and failure analysis

## Does CPT improve instruction following?

CPT + SFT scored **0.1775 points higher** than direct SFT on average, but the evidence is inconclusive. Across 100 matched prompts it won 32, tied 38 and lost 30. The 95% paired bootstrap interval was **−0.005 to +0.3625**. It includes zero. The improvement came from English responses (+0.370), while Urdu changed by −0.015. The two language versions of each topic were resampled together.

| Model | Judge / 5 | Urdu responses | English responses | Urdu test PPL ↓ | English test PPL ↓ |
|---|---:|---:|---:|---:|---:|
| Base | 2.5275 | 2.340 | 2.715 | 17.134 | 16.408 |
| Official Instruct | 2.9000 | 2.210 | 3.590 | 18.530 | 17.432 |
| Direct SFT | 2.7450 | 2.585 | 2.905 | 13.748 | 17.468 |
| CPT alone | — | — | — | 6.274 | 17.073 |
| CPT + SFT | 2.9225 | 2.570 | 3.275 | 7.814 | 17.887 |

The selected 80/20 CPT checkpoint reduced held-out Urdu perplexity by 63.4% from base while English perplexity rose 4.1%. After SFT, the CPT pipeline retained a large Urdu perplexity advantage over direct SFT but had worse English perplexity. Lower corpus perplexity did not translate into higher Urdu judge scores. The [Stage 2 comparison](../../stage2/README.md) used validation data to select the ratio. This table uses the separate test split.

CPT + SFT scored highest on QA (3.256), while Instruct led summarization (3.467). Translation was the weakest task for both SFT models (2.125 direct and 2.267 with CPT). The 0.0225 overall margin over Instruct is descriptive only.

![Judge scores and held-out perplexity](comparison.png)

## Why the 128-token limit matters

| Model | Reached cap | Adjacent repeat | Both | FilterWhere artifact |
|---|---:|---:|---:|---:|
| Base | 97 | 17 | 16 | 0 |
| Instruct | 48 | 4 | 3 | 0 |
| Direct SFT | 100 | 67 | 67 | 27 |
| CPT + SFT | 100 | 54 | 54 | 15 |

Each column counts responses out of 100 and categories overlap. No answers were empty. A cap indicates 128 generated tokens without the configured EOS or ChatML end marker. It cannot establish whether the intended answer was already complete. The repeat check finds identical adjacent spans of at least 12 characters with optional intervening whitespace. It misses short loops and paraphrases and can flag legitimate repetition. The artifact check is a literal substring search. [Breakdown by task and language](generation_audit.csv).

The common greedy decoder used the same prompt wrapper and cap for everyone. Instruct stopped early on 52 prompts, so the code can terminate. The cause of the two SFT models' failure to stop remains unconfirmed. Stage 3 labels the turn-ending token and Stage 4 accepts it. Both models sometimes continue past a plausible answer into contradictions or unrelated text. The judge sees that entire bounded output. A fixed token budget can also allow different amounts of text in the two languages.

**Keep this run as the primary fixed-budget evaluation.** It measures delivered answers under a shared limit. A higher limit alone may extend loops. Do not trim answers retroactively or rerun just one model. Corpus perplexity uses teacher-forced text and is independent of this cap. For deployment, investigate stopping on fresh development prompts, log terminal token IDs and compare raw and merged adapters. Any alternative decoding policy reported as a comparison should be applied to all four models and judged again separately.

## Review of 24 low-scoring outputs

One lowest-scoring response per model, task and output language, with ties resolved by the stored judge order. These are qualitative examples selected for diagnosis, not prevalence estimates. IDs refer to [the frozen benchmark](../../stage4/prompts.jsonl). This is an AI-assisted review, not independent human scoring.

| Model | Prompt ID | Observed failure |
|---|---|---|
| Base | qa-18-en | Echoes the tulip inference question and loops on “niece” instead of giving a counterexample. |
| Base | qa-17-ur | Repeats Urdu auxiliary verbs and never identifies the door. |
| Base | summary-14-en | Invents a weather forecast and degenerates into punctuation instead of reporting the refund. |
| Base | summary-10-ur | Copies the market passage and repeats the instruction. |
| Base | translation-12-en | Repeats Urdu words rather than translating the power outage into English. |
| Base | translation-15-ur | Echoes the English request to save a report instead of translating it. |
| Instruct | qa-16-en | Gives Ramadan instead of Muharram in an otherwise concise answer. |
| Instruct | qa-20-ur | Says the museum is open despite the Monday closure rule. |
| Instruct | summary-14-en | Claims financial losses despite the explicit full refund. |
| Instruct | summary-14-ur | Produces unrelated prose about education and omits the concert cancellation. |
| Instruct | translation-01-en | Gives repetitive non-English text instead of the folder request. |
| Instruct | translation-15-ur | Switches into Persian phrasing about an application and loses the request to save a copy. |
| Direct | qa-16-en | Names Ramadan and repeats an explanation about fasting. |
| Direct | qa-14-ur | Gives 1/10 instead of 0.8 and ignores the number-only constraint. |
| Direct | summary-01-en | Invents weekend hours and confuses opening and closing times. |
| Direct | summary-05-ur | Copies the input and adds an unsupported first-person account of the outage. |
| Direct | translation-12-en | Invents house construction and school attendance, then switches languages. |
| Direct | translation-01-ur | Loses the folder and deadline and repeats an unrelated code-like fragment. |
| CPT + SFT | qa-16-en | Gives Ramadan, then repeats claims about selflessness. |
| CPT + SFT | qa-16-ur | Introduces Hiroshima and a mosque instead of naming Muharram. |
| CPT + SFT | summary-02-en | Copies the passage and assigns repairs to the wrong bridge. |
| CPT + SFT | summary-06-ur | Distorts the council action and adds unrelated family details. |
| CPT + SFT | translation-02-en | Changes the last bus to the last day and continues in Urdu. |
| CPT + SFT | translation-08-ur | Loses the safe landing, echoes the English source and repeats unrelated text. |

## Limits and evidence

The single same-family judge assigned 2 to 1,008 of 1,600 criterion ratings. Restricted digit scoring, shared model-family bias, short prompts, one training seed and one decoding policy limit generalization. The bootstrap captures topic sampling only. Human bilingual review would strengthen any claims about fluency. Treat the model as an experimental prototype.

[Judge configuration](judge_config.json) · [Scores](scores.csv) · [Paired comparison](cpt_sft_minus_direct.json) · [Perplexity](perplexity.csv)
