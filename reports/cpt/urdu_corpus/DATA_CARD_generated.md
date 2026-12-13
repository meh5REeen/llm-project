# DATA CARD: Urdu corpus

## 1. Sources

| Source | URL | Licence / terms | Genre | Collected by me | Collection date | Raw MB | Cleaned MB | Docs |
|---|---|---|---|---|---|---|---|---|
| jang | https://jang.com.pk | TODO: terms of use checked on <date> | news | yes | TODO | 25.92 | 25.90 | 12287 |
| independent_urdu | https://www.independenturdu.com | TODO: terms of use checked on <date> | news | yes | TODO | 24.55 | 23.93 | 3709 |
| express_live | https://www.express.pk/live-blog | TODO: terms of use checked on <date> | news (live blog) | yes | TODO | 0.54 | 0.53 | 7 |
| urdu_wikipedia | https://dumps.wikimedia.org/urwiki/ | TODO: CC BY-SA, verify | encyclopedia | no | TODO | 377.12 | 328.22 | 178744 |
| ufal_urdu_mono | TODO (the download page you used) | TODO (read it) | TODO (check the paper) | no | 2026-10-10 | 717.30 | 715.75 | 109292 |
| makhzan | https://github.com/zeerakahmed/makhzan | Use for analysis/research/development allowed; redistribution/republication not allowed | edited publications (check metadata) | no | 2026-10-10 | 52.57 | 50.87 | 6212 |

Cleaned text collected by me (scraping): **50.36 MB** (requirement: at least 50 MB).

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

Documents: 331753 read, 4202 dropped as too short or non-Urdu, 1930 exact duplicates, 15370 dropped after boilerplate removal, 310251 kept.

## 4. Normalization decisions

- NFKC first (folds Arabic presentation forms). Arabic yeh/alef maksura -> U+06CC; Arabic and swash kaf -> U+06A9; Arabic heh U+0647 -> U+06C1; U+06BE kept separate; U+0629 -> U+06C3.
- Tatweel and diacritics U+064B-U+0652 removed (inconsistent usage would split one word into several tokens). Urdu punctuation kept.
- Digits: Arabic-Indic and Extended Arabic-Indic digits converted to ASCII 0-9.
- ZWNJ (U+200C) policy: **remove**. Raw text contained 6516 ZWNJ characters. TODO: justify (e.g. usage is inconsistent across sources, so the same word with and without it would become different tokens).
- Other invisible characters (ZWJ, direction marks, BOM, soft hyphen) removed; whitespace collapsed.

## 5. Known gaps and biases

| Genre | MB | Share |
|---|---|---|
| TODO (check the paper) | 715.75 | 62.5% |
| encyclopedia | 328.22 | 28.7% |
| edited publications (check metadata) | 50.87 | 4.4% |
| news | 49.83 | 4.4% |
| news (live blog) | 0.53 | 0.0% |

TODO: write 3-5 bullets, e.g. dominant genre, time period covered by scraped news, topics that dominate (politics?), few literary or informal texts, dialect/script variation, near-duplicate stories not removed.
