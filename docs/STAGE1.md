# Stage 1: Data Collection

Stage 1 prepares the two datasets that the later stages train on.

| Dataset | What it is for | Where it is | Size |
|---|---|---|---|
| **CPT corpus** | Stage 2: the model reads lots of Urdu (plus some English) to learn the language | `data/mixed_cpt/` | about 579 million tokens |
| **SFT dataset** | Stage 3: the model learns to follow instructions and answer questions in Urdu and English | `data/sft/final/` | 51,078 examples |

A *token* is a small piece of a word. It's the unit the model counts text in. We counted tokens with the same tokenizer the model uses (Qwen2.5-0.5B), without changing it.

Both datasets are already split into **train**, **val** and **test** files, so the later stages can use them directly.

## 1. The CPT corpus (for Stage 2)

This is plain text. It is **75% Urdu and 25% English**, so the model learns Urdu without forgetting English.

| Split | Urdu tokens | English tokens | Total |
|---|---:|---:|---:|
| Train | 425.2M | 141.7M | 566.9M |
| Val | 4.3M | 1.4M | 5.7M |
| Test | 4.5M | 1.5M | 6.0M |

- **Urdu text:** 310,251 documents from our earlier Urdu corpus (news sites such as Jang, Express and Independent Urdu, plus Urdu Wikipedia and other collections).
- **English text:** a sample of FineWeb-Edu, a public collection of educational web pages. We kept only clearly English pages of reasonable length and removed duplicates.
- **No overlap between splits:** no document appears in more than one of train, val and test.

Each line of `data/mixed_cpt/*.jsonl` is one document:

```json
{"text": "...", "language": "ur", "tokens": 593, "split": "val"}
```

## 2. The SFT dataset (for Stage 3)

Each example is a question or instruction with its answer, ready to use with Qwen's chat format.

| Split | Total | Urdu answers | English answers | Urdu summarization |
|---|---:|---:|---:|---:|
| Train | 45,991 | 23,491 | 22,500 | 1,000 |
| Val | 2,542 | 1,294 | 1,248 | 45 |
| Test | 2,545 | 1,296 | 1,249 | 47 |

The examples cover these task types:

| Task | Urdu | English |
|---|---:|---:|
| Question answering | 6,000 | 8,498 |
| Reasoning | 5,500 | 200 |
| Translation | 3,500 (English to Urdu) | 3,500 (Urdu to English) |
| Writing / generation | 4,989 | 2,500 |
| Classification | 2,000 | 1,799 |
| Summarization | 1,092 | 1,000 |
| Sentiment | 1,500 | n/a |
| Ethics | 1,500 | n/a |
| Information extraction | n/a | 1,000 |
| General instructions | n/a | 6,500 |

The split is about half Urdu and half English by number of examples. English answers are longer, so by amount of text it's about 64% English and 36% Urdu.

**Where the examples come from:**

- **Urdu:** `large-traversaal/urdu-instruct`, which has Urdu questions, instructions and answers.
- **Urdu summarization:** XL-Sum, a collection of BBC Urdu news articles with short summaries.
- **English:** `databricks-dolly-15k` (written by people) and a sample of `ultrachat_200k`.

**How we built it:**

1. **Cleaned the text.** We fixed formatting problems, removed stray English labels from Urdu answers, and checked each example was in the right language and script.
2. **Filtered out bad examples.** We removed duplicates, examples that were too long or too short, and examples whose answers contradicted each other.
3. **Spot-checked quality.** We reviewed 237 sample examples with ChatGPT's help, which is not the same as human review. 78 of them were rejected and removed. The mistakes we found included wrong maths answers, wrong facts and missing text.
4. **Picked a balanced set.** We chose a fixed number of examples per task type and language. We left out some English sentiment and classification labels that weren't reliable.
5. **Added Urdu summarization.** XL-Sum summaries often mention facts that the article doesn't contain. So we kept only article–summary pairs where almost all the summary's words and every number appear in the article. About 1,700 out of 67,665 articles passed, and we used 1,100 of them.
6. **Split into train, val and test.** Similar examples were kept together so the same or nearly the same example can't appear in both training and testing.
7. **Checked against the CPT corpus.** We found 11 val/test examples whose text also appears in the CPT training text, and removed them.

Each line of `data/sft/final/*.jsonl` is one example:

```json
{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}],
 "candidate_language": "ur", "category": "summarization", ...}
```

Training only needs `messages`. The other fields say where the example came from and which checks it passed.

## 3. How to re-run it

Run the scripts from the project folder, in the order below. Each one uses the output of the one before it.

**CPT corpus** (`data_collection/cpt/`)

| Step | Script | What it does |
|---|---|---|
| 1 | `analyze_urdu_tokens.py` | Measures the size of the Urdu corpus |
| 2 | `inspect_english_dataset.py` | Takes a first look at FineWeb-Edu |
| 3 | `collect_english_replay.py` | Downloads the English text |
| 4 | `clean_english_replay.py` | Cleans the English text |
| 5 | `prepare_mixed_cpt.py` | Mixes Urdu and English into the final 75/25 files |

**SFT dataset** (`data_collection/sft/`)

| Step | Script | What it does |
|---|---|---|
| 1 | `inspect_urdu_sft.py` | Takes a first look at the Urdu data |
| 2 | `inspect_english_sft.py` | Downloads and inspects the English data |
| 3 | `curate_urdu_sft.py` | Cleans the Urdu examples |
| 4 | `filter_sft_candidates.py` | Filters out bad examples |
| 5 | *(script removed)* | Second quality check. Its output is kept in `data/sft/targeted_review/` |
| 6 | `select_bilingual_sft.py` | Picks the balanced set |
| 7 | `finalize_sft_splits.py` | Splits into train, val and test |
| 8 | `add_urdu_summarization.py` | Adds the filtered Urdu summarization examples |
| 9 | `check_cpt_overlap.py` | Checks the SFT data against the CPT text |

**Things to know before re-running:**

- Step 5's script was removed, so keep `data/sft/targeted_review/`. Step 6 needs it.
- After re-running step 8, re-run step 9 too, then remove any val/test examples it flags. Otherwise removed examples can come back.
- Step 9 can give slightly different results each time for borderline cases.
- To save disk space we deleted some large in-between files (about 520 MB). Nothing in the final data depends on them. Re-running steps 4 and 6 recreates most of them.

## 4. Reports

Every script writes a small `.json` file with its counts (how many examples went in, how many were removed and why). Nothing trains on these. They are the evidence behind the numbers in our report. Copies are in `reports/`.

| Folder | What is in it |
|---|---|
| `reports/cpt/` | Corpus sizes, English cleaning results, and the final 75/25 mix |
| `reports/cpt/urdu_corpus/` | The data card and per-source counts for the Urdu corpus |
| `reports/sft/` | Cleaning and selection results, the split and leakage checks, the summarization filter results, and example records (`*_samples.json`) |

Some reports were written before the Urdu summarization was added, so their totals are a little lower than the numbers on this page. The numbers on this page are the final ones.

The scripts write their reports into `data/`. If you re-run a script, copy the new report into `reports/`.

## 5. Limitations

- **Quality checks used ChatGPT, not people.** Only a small sample (237 examples) was reviewed. The rest passed automatic filters only.
- **Urdu summarization is limited.** There are 1,000 training examples, all BBC Urdu news. Our filter compares words, not meaning, so a few summaries with unsupported claims could still get through.
- **Leakage checks catch copies, not paraphrases.** They find identical and near-identical text, but not the same idea written differently.
- **Licences.** The sources have different licences, and some forbid commercial use (CC BY-NC-SA for XL-Sum and parts of the Urdu corpus, plus publisher-owned news text). The dataset text can't be published publicly, and the model weights should carry the non-commercial terms.

## 6. Project layout and Git

```
docs/STAGE1.md        this file
data_collection/      the Stage 1 scripts (cpt/ and sft/)
reports/              the small report files (cpt/ and sft/)
data/                 all datasets (not in Git)
```

Git stores the code, this document and `reports/`. The `data/` folder is **not** in Git, because it's 5.2 GB and contains licensed text. GitHub also rejects files over 100 MB. Also left out are the virtual environment, secrets (`.env`) and model weights.

To share the data with teammates, copy `data/` directly, for example over a shared drive.
