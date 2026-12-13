"""Stage 1: first-pass Urdu SFT curation. Does not modify source data."""
import csv
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import HfApi
from transformers import AutoTokenizer
from tqdm import tqdm

SOURCE = 'large-traversaal/urdu-instruct'
MODEL = 'Qwen/Qwen2.5-0.5B'
SEED = 42
OUT = Path('data/sft/urdu_curation')
BATCH = 128
MIN_TOKENS = {'classification': 1, 'sentiment': 1, 'qa': 2,
              'translation': 2, 'reasoning': 5, 'generation': 10,
              'ethics': 5, 'summarization': 10}
LABELS = {'reasoning': 'حل', 'answer': 'جواب', 'explanation': 'وضاحت',
          'solution': 'حل', 'conclusion': 'نتیجہ', 'step': 'مرحلہ'}
LABEL_RE = re.compile(r'(?im)^(\s*)(Reasoning|Answer|Explanation|Solution|Conclusion|Step)\s*[:：]')
SPECIAL_RE = re.compile(r'<\|[^|\n]+\|>')
SUMMARY_RE = re.compile(r'خلاص[ہے]|تلخیص|summari[sz](?:e|ation)|summary', re.I)
TO_EN = re.compile(r'انگریزی\s+(?:میں\s+)?ترجمہ|انگریزی\s+میں\s+(?:لکھ|منتقل)|\b(?:to|into)\s+English\b|English\s+translation', re.I)
TO_UR = re.compile(r'اردو\s+(?:میں\s+)?ترجمہ|اردو\s+میں\s+(?:لکھ|منتقل)|\b(?:to|into)\s+Urdu\b|Urdu\s+translation', re.I)
AMBIGUOUS = 'تاش کے پتوں میں دل کیسے بنتے ہیں؟ a) a قلب b) b تاش c) c دل'


def clean(text):
    text = unicodedata.normalize('NFC', str(text or ''))
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ufeff]', '', text)
    return text.strip()


def key(text):
    return hashlib.sha256(' '.join(clean(text).split()).encode('utf-8')).hexdigest()


def script_ratios(text):
    letters = [c for c in text if c.isalpha()]
    n = len(letters)
    if not n:
        return 0., 0., 0
    names = [unicodedata.name(c, '') for c in letters]
    return (sum('ARABIC' in name for name in names) / n,
            sum('LATIN' in name for name in names) / n, n)


def direction(prompt):
    en, ur = bool(TO_EN.search(prompt)), bool(TO_UR.search(prompt))
    if en == ur:
        return 'unknown'
    return 'en' if en else 'ur'


def normalize_labels(prompt, response, category):
    # Only format labels in Urdu-side reasoning/QA, never translation.
    p_ar, _, _ = script_ratios(prompt)
    r_ar, _, _ = script_ratios(LABEL_RE.sub('', response))
    if category in {'reasoning', 'qa'} and p_ar >= .70 and r_ar >= .70:
        return LABEL_RE.sub(lambda m: m[1] + LABELS[m[2].lower()] + ':', response)
    return response


def write_jsonl(path, rows):
    with path.open('w', encoding='utf-8', newline='\n') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    revision = HfApi().dataset_info(SOURCE).sha
    ds = load_dataset(SOURCE, revision=revision)
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    # Never select an exact prompt from the official test split for training.
    heldout = {key(r['instruction']) for r in ds['test']}
    seen = set()
    stats = Counter()
    flags = Counter()
    by_category = defaultdict(Counter)
    candidates, pending, rejected = [], [], []
    train = ds['train']
    for start in tqdm(range(0, len(train), BATCH), desc='Curating Urdu SFT'):
        batch = train[start:start+BATCH]
        prompts = [clean(x) for x in batch['instruction']]
        original = [clean(x) for x in batch['output']]
        cats = [str(x).lower().strip() for x in batch['category']]
        responses = [normalize_labels(p,r,c) for p,r,c in zip(prompts, original, cats)]
        lengths = tokenizer(responses, add_special_tokens=False, truncation=False,
                            return_attention_mask=False, verbose=False)['input_ids']
        for offset, (p, raw, r, c, ids) in enumerate(zip(prompts, original, responses, cats, lengths)):
            stats['read'] += 1
            by_category[c]['read'] += 1
            row = {'source': SOURCE, 'source_revision': revision, 'source_split': 'train',
                   'source_id': start + offset, 'license': 'CC-BY-SA-4.0', 'category': c,
                   'messages': [{'role':'user','content':p},{'role':'assistant','content':r}],
                   'response_tokens':len(ids), 'prompt_hash':key(p)}
            if raw != r:
                row['original_response'] = raw
                stats['labels_normalized'] += 1
            hard = None
            if not p or not r: hard = 'empty'
            elif SPECIAL_RE.search(p) or SPECIAL_RE.search(r): hard = 'special_token'
            elif row['prompt_hash'] in heldout: hard = 'official_test_prompt_overlap'
            elif row['prompt_hash'] == key(AMBIGUOUS): hard = 'known_ambiguous_question'
            elif row['prompt_hash'] in seen: hard = 'duplicate_prompt'
            if hard:
                row['rejection_reason'] = hard
                rejected.append(row)
                stats['rejected'] += 1
                stats['reject_' + hard] += 1
                by_category[c]['rejected'] += 1
                continue
            seen.add(row['prompt_hash'])
            reasons = []
            pa, pl, pn = script_ratios(p)
            ra, rl, rn = script_ratios(r)
            if len(ids) < MIN_TOKENS.get(c, 2): reasons.append('short_response')
            if c == 'translation':
                target = direction(p)
                row['requested_output_language'] = target
                if target == 'unknown': reasons.append('translation_direction_unclear')
                elif rn and ((target == 'ur' and ra < .70) or (target == 'en' and rl < .85)):
                    reasons.append('translation_output_script_mismatch')
                elif not rn: reasons.append('translation_output_no_letters')
                if target != 'unknown': row['candidate_language'] = target
            else:
                if pa >= .70 and ra >= .70:
                    row['candidate_language'] = 'ur'
                elif pl >= .85 and rl >= .85:
                    row['candidate_language'] = 'en'
                else:
                    reasons.append('nontranslation_language_or_script_review')
                if SUMMARY_RE.search(p): reasons.append('possible_summarization_verify_source_passage')
            row['review_flags'] = reasons
            if reasons:
                row['status'] = 'pending_review'
                pending.append(row)
                stats['pending_review'] += 1
                by_category[c]['pending_review'] += 1
                flags.update(reasons)
            else:
                row['status'] = 'automatic_pass_not_semantically_verified'
                candidates.append(row)
                stats['automatic_pass'] += 1
                by_category[c]['automatic_pass'] += 1
    assert stats['read'] == len(candidates) + len(pending) + len(rejected)
    write_jsonl(OUT/'candidates.jsonl', candidates)
    write_jsonl(OUT/'review_queue.jsonl', pending)
    write_jsonl(OUT/'rejected.jsonl', rejected)
    # Human audit: sample up to 30 candidates and 15 flagged records per category.
    rng = random.Random(SEED)
    audit = []
    for pool, limit in [(candidates,30),(pending,15)]:
        groups = defaultdict(list)
        for row in pool: groups[row['category']].append(row)
        for category, rows in sorted(groups.items()):
            audit.extend(rng.sample(rows, min(limit, len(rows))))
    # JSONL preserves multiline Urdu, and CSV gives a convenient editable review sheet.
    write_jsonl(OUT/'audit_sample.jsonl', audit)
    with (OUT/'audit_sample.csv').open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['source_id','category','status','flags','instruction','response','decision','notes'])
        for r in audit:
            w.writerow([r['source_id'],r['category'],r['status'],';'.join(r['review_flags']),
                        r['messages'][0]['content'],r['messages'][1]['content'],'',''])
    result = {'dataset': SOURCE, 'revision': revision, 'tokenizer': MODEL, 'seed':SEED,
              'official_test_records_excluded': len(ds['test']), 'counts':dict(stats),
              'review_flags':dict(flags), 'by_category':{c:dict(v) for c,v in by_category.items()},
              'candidate_languages':dict(Counter(r.get('candidate_language','unknown') for r in candidates)),
              'audit_sample_size':len(audit), 'ethics_cap_applied':False,
              'summarization_supplement_added':False,
              'semantic_review_completed':False}
    (OUT/'urdu_curation_stats.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(result,indent=2,ensure_ascii=False))
    print('\nFirst-pass curation complete. Review pending records and audit sample before final selection.')


if __name__ == '__main__':
    main()
