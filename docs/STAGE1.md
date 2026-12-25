# Stage 1 dataset card

Use the [release manifest](../reports/stage1/manifest.json) for counts by language, task and SFT source, content and response token totals, and file checksums. The [changes](../reports/stage1/changes.json) use original one-based file lines. Original snapshots are private. [Rebuild and verification](../README.md).

## Verified release

578,445,534 CPT tokens and 51,054 SFT examples. SFT token columns group full message content by response language. All six input splits passed independent token recounts. All 187 normalized documents were retokenized. Of 14,124 evaluation records, 629 have some shared wording and zero meet the substantial-overlap threshold after cleanup.

| Split | Records | Urdu tokens | English tokens |
|---|---:|---:|---:|
| mixed_cpt/test.jsonl | 4,617 | 4,460,097 | 1,495,347 |
| mixed_cpt/train.jsonl | 440,698 | 425,192,826 | 141,640,541 |
| mixed_cpt/val.jsonl | 4,422 | 4,237,457 | 1,419,266 |
| sft/final/test.jsonl | 2,543 | 186,840 | 342,318 |
| sft/final/train.jsonl | 45,969 | 3,572,989 | 6,206,204 |
| sft/final/val.jsonl | 2,542 | 185,964 | 338,373 |

The original six files are under data/stage1_original and in the unchanged data.zip. Use data/stage1_release/human_review.csv for a new review.

## Provenance

- The [Assignment 1 data card](../reports/cpt/urdu_corpus/DATA_CARD.md) documents sources, extraction, HTML and wiki removal, Unicode mappings, filtering, boilerplate removal and the original split. Sources include Jang, Independent Urdu, Express Live, UFAL, Urdu Wikipedia and Makhzan. Original crawls and clean_pipeline.py are unavailable here. The reproducible release starts from the supplied Assignment 1-derived CPT and SFT splits. Matching earlier collection runs requires the upstream inputs and revisions.
- English replay comes from FineWeb-Edu. The original token-aware interleaving targets 25% English. CPT records have text, language, split and token count including one EOS. Preserve full text by packing or chunking with a single document boundary, never silently truncating each document.
- Urdu instruction data comes from large-traversaal/urdu-instruct and the Urdu training split of XL-Sum. English examples come from Dolly and UltraChat. Translation language denotes the response. Use only messages for instruction tuning. Prompt and response counts exclude future template overhead.
- The supplied data card and record metadata list attribution, share-alike, noncommercial and redistribution restrictions. Keep texts private. Verify applicable source terms before distributing derivatives.

## Quality controls

1. Keep original split membership and discard duplicates after final NFC normalization. Compare lowercase, whitespace-normalized CPT text and NFKC case-folded SFT prompts. Quarantine markup candidates and corrupted or ambiguous examples. Recount changed text with the pinned tokenizer.
2. Compare disjoint held-out 32-word blocks against every sliding CPT training window and test against validation. Flag at least half the complete blocks with at least three matches, requiring all for shorter documents. One shared passage alone can be boilerplate. Matches may span multiple documents.
3. Compare every distinct 10-word window of each held-out instruction plus answer against CPT training and validation. Flag at least 30% with three matches. For fewer than twelve words compare the entire pair. A separate reverse check compares SFT training against CPT held-out text using at least three shared windows and 30% coverage. These checks cannot rule out paraphrases, partial fragments or every semantic error.
4. Original grouped SFT split creation used source and article identities, translations and MinHash. The final validator checks prompt, source, group and UID separation, language metadata, roles, totals, and text integrity. The pre-release reports in reports/sft and reports/cpt are historical.
5. A private 500-example worksheet samples 50 training rows per response language for QA, translation, summarization, reasoning and other tasks using sorted SHA-256 IDs. Human review is pending. Check accuracy, fluency, support, translation direction and instruction adherence. Record decisions in a separate copy. Earlier LLM-assisted panels accepted 159 of 237 and excluded 78, including uncertain cases. This targeted sample does not estimate overall accuracy.

## Replay the recorded SFT review

Run in a fresh scratch directory with paths set as in README. The original panels are stored in the two supplied audit CSVs. Their UID membership and decisions are inputs. The original sampling heuristic for the second panel is unavailable.

```sh
WORK="$(mktemp -d)"
python3 data_collection/sft/filter_sft_candidates.py --sft "$DATA/sft" --out "$WORK/filter" --tokenizer "$DATA/tokenizer.json"
python3 data_collection/sft/targeted_review.py "$DATA/sft" "$WORK/filter/candidates.jsonl" "$WORK/refined.jsonl"
python3 data_collection/sft/select_bilingual_sft.py --input "$WORK/refined.jsonl" --output-dir "$WORK/selected"
```

The replay reproduced 82,279 refined candidates and 49,989 selected UID/category/message triples. The selection order differs from the supplied historical order. Published builds use the frozen grouped splits including XL-Sum and prior quarantine decisions. Do not overwrite them with the replay.

## Ratio plans

Optional CSV plans reference one-based lines of the frozen training split. Seed 42 samples without replacement, with nested per-language pools. Each plan has 100 million tokens by default. Reserve the final token of each allocation for EOS, including the last partial document per language. Validation and test are fixed. No training runs are part of Stage 1.
