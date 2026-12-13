"""Stage 1: add a small, faithfulness-filtered Urdu summarization set to the final SFT splits.

Source: XL-Sum Urdu (csebuetnlp/xlsum, CC BY-NC-SA 4.0), TRAIN split only. XL-Sum val/test are left untouched
(usable as held-out Urdu summarization references in Stage 4).

Why a filter: XL-Sum summaries are the article's lead sentence, which is excluded from the body, so many summaries
state facts that the body never mentions (this is why XL-Sum was dropped earlier). We keep only pairs where
  * >= SUPPORT of the summary's content words (excluding the 200 most frequent corpus words) occur in the body,
  * every number in the summary occurs in the body,
  * body 120-550 words, summary 12-60 words, >= 5 content words, no inline "related links" block,
  * prompt+response <= MAX_TOKENS Qwen2.5 tokens.
This is a lexical heuristic, not a semantic check.

Existing SFT records and their split assignments are not changed; previously added XL-Sum records are replaced (idempotent).
"""
import collections, hashlib, json, os, random, re, sys, unicodedata
from pathlib import Path
from transformers import AutoTokenizer

XLSUM = Path('data/sft/raw/xlsum/urdu_train.jsonl')
REVISION = '30fece425f9a3866e04321773ca7a80056d55ca6'
FINAL = Path('data/sft/final')
MODEL, SEED, MAX_TOKENS = 'Qwen/Qwen2.5-0.5B', 42, 1984
SUPPORT, N_TRAIN, N_VAL, N_TEST = 0.9, 1000, 50, 50
SOURCE = 'csebuetnlp/xlsum'
PROMPTS = ['درج ذیل خبر کا مختصر خلاصہ لکھیں۔',
           'نیچے دی گئی تحریر کا ایک یا دو جملوں میں خلاصہ پیش کریں۔',
           'مندرجہ ذیل متن کو پڑھ کر اس کا جامع خلاصہ لکھیں۔',
           'مختصراً بیان کریں کہ اس خبر میں کیا کہا گیا ہے۔']
NONWORD = re.compile(r'[^\w]+')
DIGITS = re.compile(r'[0-9۰-۹٠-٩]+')
RELATED = 'یہ بھی پڑھیے'


def clean(t):
    t = unicodedata.normalize('NFC', t).replace('\r\n', '\n').replace('\r', '\n')
    return ' '.join(re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f﻿]', '', t).split())


def words(t): return NONWORD.sub(' ', unicodedata.normalize('NFKC', t)).split()
def sha(t): return hashlib.sha256(t.encode('utf-8')).hexdigest()
def norm(t): return ' '.join(words(t.lower()))


def main():
    rows = [json.loads(l) for l in XLSUM.open(encoding='utf-8')]
    freq = collections.Counter(w for r in rows for w in set(words(r['text'])))
    stop = {w for w, _ in freq.most_common(200)}
    stats = collections.Counter(xlsum_train_articles=len(rows))
    passing, seen = [], set()
    for r in rows:
        body, summ = clean(r['text']), clean(r['summary'])
        nb, ns = len(words(body)), len(words(summ))
        content = [w for w in words(summ) if w not in stop and not DIGITS.fullmatch(w)]
        bset, bn = set(words(body)), unicodedata.normalize('NFKC', body)
        support = sum(w in bset for w in content) / max(len(content), 1)
        if not (120 <= nb <= 550 and 12 <= ns <= 60): stats['rejected_length'] += 1; continue
        if RELATED in body: stats['rejected_related_links_block'] += 1; continue
        if len(content) < 5: stats['rejected_too_few_content_words'] += 1; continue
        if not all(n in bn for n in DIGITS.findall(unicodedata.normalize('NFKC', summ))): stats['rejected_number_not_in_body'] += 1; continue
        if support < SUPPORT: stats['rejected_low_support'] += 1; continue
        k1, k2 = sha(norm(summ)), sha(norm(body)[:300])
        if k1 in seen or k2 in seen: stats['rejected_duplicate'] += 1; continue
        seen |= {k1, k2}
        passing.append((r, body, summ, round(support, 3)))
    stats['passed_filters'] = len(passing)

    existing, existing_prompts = {}, set()
    for sp in ('train', 'val', 'test'):
        recs = [json.loads(l) for l in (FINAL / f'{sp}.jsonl').open(encoding='utf-8')]
        existing[sp] = [x for x in recs if x.get('source') != SOURCE]
        stats[f'previous_xlsum_records_replaced_{sp}'] = len(recs) - len(existing[sp])
        existing_prompts |= {x['prompt_hash'] for x in existing[sp]}

    rng = random.Random(SEED); rng.shuffle(passing)
    tok = AutoTokenizer.from_pretrained(MODEL)
    want = N_TRAIN + N_VAL + N_TEST
    new = []
    for i, (r, body, summ, support) in enumerate(passing):
        if len(new) == want: break
        prompt = f'{PROMPTS[len(new) % len(PROMPTS)]}\n\n{body}'
        ph = sha(' '.join(prompt.split()))
        if ph in existing_prompts: stats['rejected_prompt_already_in_sft'] += 1; continue
        pt, rt = len(tok(prompt)['input_ids']), len(tok(summ)['input_ids'])
        if pt + rt > MAX_TOKENS: stats['rejected_over_token_limit'] += 1; continue
        new.append({'source': SOURCE, 'source_revision': REVISION, 'source_split': 'train', 'source_id': r['id'],
                    'source_url': r['url'], 'license': 'CC-BY-NC-SA-4.0', 'category': 'summarization',
                    'messages': [{'role': 'user', 'content': prompt}, {'role': 'assistant', 'content': summ}],
                    'response_tokens': rt, 'prompt_tokens': pt, 'content_tokens': pt + rt, 'prompt_hash': ph,
                    'pair_hash': sha(ph + '\x1f' + ' '.join(summ.split())), 'uid': sha(f'{SOURCE}:{r["id"]}'),
                    'candidate_language': 'ur', 'original_category': 'summarization', 'category_method': 'source_or_mapping',
                    'review_flags': [], 'summary_body_lexical_support': support,
                    'status': 'automatic_pass_not_semantically_verified', 'semantic_review': 'not_reviewed',
                    'selection_review_status': 'lexical_faithfulness_filter_not_individually_verified',
                    'group_id': 'xlsum_' + sha(r['id'])[:14]})
    if len(new) < want: sys.exit(f'only {len(new)} examples available, wanted {want}')
    for j, x in enumerate(new): x['sft_split'] = 'train' if j < N_TRAIN else 'val' if j < N_TRAIN + N_VAL else 'test'

    for sp in ('train', 'val', 'test'):
        out = existing[sp] + [x for x in new if x['sft_split'] == sp]
        tmp = FINAL / f'{sp}.jsonl.tmp'
        with tmp.open('w', encoding='utf-8') as f:
            for x in out: f.write(json.dumps(x, ensure_ascii=False) + '\n')
        os.replace(tmp, FINAL / f'{sp}.jsonl')
        stats[f'final_{sp}_records'] = len(out)
        stats[f'added_{sp}'] = sum(x['sft_split'] == sp for x in new)
    stats = dict(stats); stats.update(seed=SEED, support_threshold=SUPPORT, stopwords='200 most frequent words by document frequency in XL-Sum Urdu train',
                 added_response_tokens=sum(x['response_tokens'] for x in new), added_content_tokens=sum(x['content_tokens'] for x in new),
                 source_revision=REVISION, license='CC BY-NC-SA 4.0 (non-commercial)')
    (FINAL / 'urdu_summarization_stats.json').write_text(json.dumps(dict(stats), indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(dict(stats), indent=2, ensure_ascii=False))


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8'); main()
