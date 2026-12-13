# DATA CARD: Urdu corpus

MB = 1,000,000 bytes of UTF-8 text. All figures come from `clean_pipeline.py` (`stats.json`). Raw MB is the size of the extracted text before cleaning, not the size of downloaded HTML or archives.

## 1. Sources

| Source | URL | Licence / terms | Genre | Collected by me | Collection date | Raw MB | Cleaned MB | Docs |
|---|---|---|---|---|---|---|---|---|
| jang | https://jang.com.pk | robots.txt: `User-agent: *` with empty `Disallow` (all paths allowed). | news | yes | 2026-10-09 to 2026-10-10 (UTC) | 25.92 | 25.90 | 12287 |
| independent_urdu | https://www.independenturdu.com | robots.txt requests a 10 s crawl delay (obeyed). | news | yes | 2026-10-10 (UTC) | 24.55 | 23.93 | 3709 |
| express_live | https://www.express.pk/live-blog | robots.txt fetched (HTTP 200), 1.5 s delay used. | news (single live blog) | yes | 2026-10-10 (UTC) | 0.54 | 0.53 | 7 |
| ufal_urdu_mono | http://hdl.handle.net/11858/00-097C-0000-0023-65A9-5 (LINDAT/CLARIAH-CZ; Jawaid, Kamran, Bojar, 2014) | CC BY-NC-SA 3.0 (non-commercial, share-alike); research use only | mixed web text: news, religion, blogs, literature, science, education and others (domains unlabeled) | no | 2026-10-10 | 717.30 | 715.75 | 109292 |
| urdu_wikipedia | https://huggingface.co/datasets/wikimedia/wikipedia (config `20231101.ur`) | CC BY-SA 3.0 and GFDL (per the dataset card) | encyclopedia | no | 2026-10-11 | 377.12 | 328.22 | 178744 |
| makhzan | https://github.com/zeerakahmed/makhzan | Free to use for analysis, research and development; redistribution or republication not allowed; copyright holders are listed in each file's metadata | edited online publications (samples inspected are mostly news-style) | no | 2026-10-10 | 52.57 | 50.87 | 6212 |

Cleaned text collected by Scraping: **50.36 MB** (requirement: at least 50 MB). Requests made: 20,942 (jang 17,019; independent_urdu 3,873; express_live 50), of which 16,006 pages were saved as documents (12,289 + 3,710 + 7) before cleaning; the cleaned counts in the table are slightly lower because a few documents were dropped by the cleaning filters. Only the plain-text file of the UFAL corpus was used (5,464,575 sentences, grouped into 50-sentence pseudo-documents); the tagged copy was not used. Makhzan's XML files were converted to JSONL with `makhzan_to_jsonl.py`.

## 2. Corpus totals

| Split | Docs | MB | Words |
|---|---|---|---|
| train.txt | 304067 | 1122.16 | 136334492 |
| val.txt | 3028 | 11.22 | 1363751 |
| test.txt | 3156 | 11.81 | 1433679 |
| **total** | 310251 | 1145.20 | 139131922 |

Unique words (regex `\w+`, across all splits): **943501**. Split: 98/1/1 by document, seed 42; `<|endoftext|>` after each document.

## 3. Cleaning steps

| Step | What it does | MB before | MB after | Removed |
|---|---|---|---|---|
| 1 Extract | strip HTML/wiki markup, URLs, emails | 1198.01 | 1197.24 | 0.1% |
| 2 Normalize | normalize(): see section 4 | 1197.24 | 1191.88 | 0.4% |
| 3 Language filter | drop lines < 50% Arabic-script letters; drop docs < 100 chars | 1191.88 | 1183.46 | 0.7% |
| 4a Exact dedup | 1930 duplicate documents removed | 1183.46 | 1181.85 | 0.1% |
| 4b Boilerplate | short lines (<= 150 chars) in >= 50 docs | 1181.85 | 1145.20 | 3.1% |

Documents: 331753 read, 4202 dropped as too short or non-Urdu, 1930 exact duplicates, 15370 dropped after boilerplate removal, 310251 kept. Wikipedia accounts for 92.6% of the total shrinkage (377.12 to 328.22 MB, a loss of 13.0%), mainly through the repeated-line filter, which typically removes recurring section headings and stock lines. Makhzan lost 3.2% and independent_urdu 2.5%; every other source lost under 3%.

## 4. Normalization decisions

- NFKC first (folds Arabic presentation forms). Arabic yeh/alef maksura -> U+06CC; Arabic and swash kaf -> U+06A9; Arabic heh U+0647 -> U+06C1; U+06BE kept separate; U+0629 -> U+06C3.
- Tatweel and diacritics U+064B-U+0652 removed, because inconsistent usage would split one word into several tokens. Urdu punctuation (۔ ، ؟) kept.
- Digits: Arabic-Indic and Extended Arabic-Indic digits converted to ASCII 0-9, because mixed digit styles are common and one convention keeps number tokens consistent.
- ZWNJ (U+200C): **removed.** The raw text contained 6516 ZWNJ characters in 1198 MB, about 5.4 per MB, but they are very unevenly spread: 1,956 of them are in Makhzan (about 37 per MB) against about 4 per MB in the rest of the corpus. That shows publishers use it inconsistently, so the same word appears with and without it, and keeping it would create duplicate token variants for one word. The cost is that a few words lose an intended visual break, which is negligible at this frequency.
- Other invisible characters (ZWJ, direction marks, BOM, soft hyphen) removed; whitespace collapsed to single spaces and newlines.

## 5. Known gaps and biases

| Genre | MB | Share |
|---|---|---|
| mixed web text (UFAL, domains unlabeled) | 715.75 | 62.5% |
| encyclopedia (Wikipedia) | 328.22 | 28.7% |
| edited online publications (Makhzan) | 50.87 | 4.4% |
| news (my scraping) | 50.36 | 4.4% |

- **Source imbalance.** UFAL is 62.5% and Wikipedia 28.7%, so the tokenizer and any model will mostly learn their vocabulary. My own current-news data is 4.4%. Validation and test follow the same mix (about 91% UFAL and Wikipedia), so scores on them mostly measure those styles.
- **Time spread.** UFAL text dates from 2014, the Wikipedia snapshot is 2023-11-01, and the Makhzan articles I sampled refer to events around 2015. The scraped news is from October 2026, so recent names, events and vocabulary appear almost only in that slice, which is politics and current-affairs heavy.
- **Register.** Wikipedia is formal, encyclopedic and full of names, places, dates and transliterated terms. There is little social media, chat, poetry or Roman Urdu, and the sources are mostly standard Pakistani Urdu.
- **Deduplication is shallow.** Only exact duplicate documents were removed. Near-duplicate news stories (agency copy) and sentences repeated across UFAL chunks remain, so mild train/test overlap is possible.
- **Pseudo-documents.** UFAL is one sentence per line, so its 109292 "documents" are artificial 50-sentence chunks, not real articles.
- **Aggressive filters.** The boilerplate filter removes any short line found in 50 or more documents, which can also remove legitimate frequent short lines. Wikipedia lost the most text to cleaning.
- **Normalization trade-offs.** Removing diacritics and ZWNJ loses information in religious text and poetry that carry full vowel marks.
- **Licences.** UFAL is non-commercial and share-alike, Wikipedia is share-alike, Makhzan may not be republished, and the scraped news belongs to its publishers. The corpus is for use inside the course and is not redistributed.

## 6. Evidence of own collection

Scraper `scraper.py`; per-site folders `scraped/<site>/` containing `robots_<date>.txt`, `crawl_log.csv` (URL, timestamp, status, bytes), `manifest.csv` (URL, title, date, chars, bytes), `docs.jsonl` and `raw_samples/`.