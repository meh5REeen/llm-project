"""Stage 1, Task 9: deterministic bilingual SFT selection.
Run from the project root. Standard library only. Does not modify source files.
Task 10 will create splits and perform leakage checks.
"""
import argparse
import hashlib
import json
import random
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

SEED = 42
DOLLY = 'databricks/databricks-dolly-15k'
ULTRA = 'HuggingFaceH4/ultrachat_200k'
DEFAULT_INPUT = Path('data/sft/targeted_review/refined_candidates.jsonl')
DEFAULT_OUTPUT = Path('data/sft/selected')
QUOTAS = {
    'ur': {'qa': 6000, 'reasoning': 5500, 'translation': 3500,
           'generation': 4989, 'classification': 2000,
           'sentiment': 1500, 'ethics': 1500},
    'en': {'qa': 8500, 'reasoning': 200, 'translation': 3500,
           'summarization': 1000, 'generation': 2500, 'classification': 1800,
           'information_extraction': 1000, 'general_instruction': 6500}
}
# Used only if a quota cannot be filled. Never relax exclusion rules or the ethics cap.
FALLBACK = {'ur': ['qa', 'reasoning', 'generation', 'classification', 'sentiment', 'translation'],
            'en': ['general_instruction', 'qa', 'generation', 'translation', 'classification', 'information_extraction']}


def read_jsonl(path):
    with path.open(encoding='utf-8') as f:
        for line_no, line in enumerate(f, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except ValueError as exc:
                    raise ValueError(f'{path}:{line_no}: {exc}') from exc


def write_jsonl(path, records):
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', encoding='utf-8', newline='\n') as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    tmp.replace(path)


def write_json(path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)


def prompt_hash(text):
    text = ' '.join(unicodedata.normalize('NFC', text).split())
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def accepted(row):
    return row.get('semantic_review') == 'accept'


def group(row):
    return row['candidate_language'], row['category']


def policy_exclusion(row):
    lang, cat = group(row)
    if row.get('semantic_review') in ('reject', 'unsure') or row.get('review_flags'):
        return 'unresolved_or_negative_review'
    if row['source'] == ULTRA and cat in ('classification', 'sentiment'):
        return 'exclude_weak_ultrachat_category'
    if cat == 'summarization' and lang == 'en':
        if row['source'] != DOLLY or not str(row.get('context') or '').strip():
            return 'english_summary_not_dolly_with_context'
    if cat == 'translation' and row.get('requested_output_language') != lang:
        return 'translation_direction_not_confirmed_by_metadata'
    if cat not in QUOTAS[lang]:
        return 'outside_planned_categories'
    return None


def validate(row):
    uid = row['uid']
    msgs = row['messages']
    if len(msgs) != 2 or [m['role'] for m in msgs] != ['user','assistant']:
        raise ValueError(f'Invalid conversation: {uid}')
    if any(not isinstance(m['content'], str) or not m['content'].strip() for m in msgs):
        raise ValueError(f'Empty message: {uid}')
    if row['candidate_language'] not in QUOTAS:
        raise ValueError(f'Invalid language: {uid}')
    p, r, c = (row[k] for k in ('prompt_tokens','response_tokens','content_tokens'))
    if not (isinstance(p,int) and isinstance(r,int) and isinstance(c,int) and p>0 and r>0 and c==p+r and c<=1984):
        raise ValueError(f'Invalid content token counts: {uid}')
    if not row.get('source') or row.get('source_id') is None:
        raise ValueError(f'Missing provenance: {uid}')


def prioritize(rows, seed, lang, cat):
    # Independent random stream for each group; prioritize individually accepted audits.
    rng = random.Random(f'{seed}/{lang}/{cat}')
    reviewed = sorted((r for r in rows if accepted(r)), key=lambda r:r['uid'])
    unreviewed = sorted((r for r in rows if not accepted(r)), key=lambda r:r['uid'])
    rng.shuffle(reviewed)
    rng.shuffle(unreviewed)
    return reviewed + unreviewed


def summarize(rows):
    per_lang = defaultdict(Counter)
    for row in rows:
        stats = per_lang[row['candidate_language']]
        stats['examples'] += 1
        for key in ('prompt_tokens','response_tokens','content_tokens'):
            stats[key] += row[key]
        stats['llm_audit_accepted'] += int(accepted(row))
    result = {k:dict(v) for k,v in sorted(per_lang.items())}
    total = sum(r['content_tokens'] for r in rows)
    response_total = sum(r['response_tokens'] for r in rows)
    for stats in result.values():
        stats['example_percent'] = round(100*stats['examples']/max(1,len(rows)),4)
        stats['content_token_percent'] = round(100*stats['content_tokens']/max(1,total),4)
        stats['response_token_percent'] = round(100*stats['response_tokens']/max(1,response_total),4)
        stats['not_individually_audited'] = stats['examples']-stats['llm_audit_accepted']
    return result


def select(input_path, output_dir, seed=SEED):
    pools = defaultdict(list)
    excluded = []
    raw_groups = Counter()
    reasons = Counter()
    seen_uids, seen_prompts = set(), set()
    for row in read_jsonl(input_path):
        validate(row)
        uid = row['uid']
        ph = prompt_hash(row['messages'][0]['content'])
        if uid in seen_uids or ph in seen_prompts:
            raise ValueError(f'Duplicate UID or normalized prompt in input: {uid}')
        seen_uids.add(uid); seen_prompts.add(ph)
        raw_groups['/'.join(group(row))] += 1
        reason = policy_exclusion(row)
        if reason:
            reasons[reason] += 1
            excluded.append({**row, 'selection_exclusion_reason':reason})
        else:
            pools[group(row)].append(row)
    if not seen_uids:
        raise ValueError('Input candidate file is empty')
    eligible = {k:prioritize(v,seed,*k) for k,v in pools.items()}
    selected = []
    used = Counter()
    adjustments = []
    for lang, quotas in QUOTAS.items():
        deficit = 0
        for cat, target in quotas.items():
            k = lang,cat
            rows = eligible.get(k,[])
            chosen = rows[:target]
            selected.extend(chosen)
            used[k] += len(chosen)
            if len(chosen) < target:
                missing = target-len(chosen)
                deficit += missing
                adjustments.append({'language':lang,'category':cat,'quota_shortfall':missing})
        for cat in FALLBACK[lang]:
            if not deficit:
                break
            k = lang,cat
            rows = eligible.get(k,[])
            extra = rows[used[k]:used[k]+deficit]
            selected.extend(extra)
            used[k] += len(extra)
            deficit -= len(extra)
            if extra:
                adjustments.append({'language':lang,'category':cat,'fallback_added':len(extra)})
        if deficit:
            raise ValueError(f'Not enough eligible {lang} records; short by {deficit}. No excluded records were restored.')
    assert len(selected) == sum(sum(q.values()) for q in QUOTAS.values())
    selected_uids = {r['uid'] for r in selected}
    assert len(selected_uids) == len(selected)
    assert len({prompt_hash(r['messages'][0]['content']) for r in selected}) == len(selected)
    assert Counter(r['candidate_language'] for r in selected) == Counter({lang:sum(q.values()) for lang,q in QUOTAS.items()})
    assert used['ur','ethics'] <= 1500
    assert all(not policy_exclusion(r) for r in selected)
    unused = [r for rows in eligible.values() for r in rows if r['uid'] not in selected_uids]
    assert len(selected)+len(unused)+len(excluded) == len(seen_uids)
    random.Random(seed).shuffle(selected)
    # Retain original provenance, messages, and audit fields. No chat template or dataset split yet.
    for row in selected:
        row['selection_review_status'] = 'llm_audit_accepted' if accepted(row) else 'automatically_filtered_not_individually_verified'
    output_dir.mkdir(parents=True,exist_ok=True)
    write_jsonl(output_dir/'selected.jsonl',selected)
    write_jsonl(output_dir/'unused_eligible.jsonl',unused)
    write_jsonl(output_dir/'policy_excluded.jsonl',excluded)
    stats = {
        'input_candidates':len(seen_uids), 'policy_excluded':len(excluded),
        'policy_exclusion_reasons':dict(reasons), 'eligible_after_policy':sum(len(v) for v in eligible.values()),
        'selected_examples':len(selected), 'unused_eligible':len(unused),
        'requested_quotas':QUOTAS, 'quota_adjustments':adjustments,
        'input_by_language_category':dict(sorted(raw_groups.items())),
        'eligible_by_language_category':{'/'.join(k):len(v) for k,v in sorted(eligible.items())},
        'selected_by_language_category':{'/'.join(k):v for k,v in sorted(used.items())},
        'selected_by_source':dict(Counter(r['source'] for r in selected)),
        'selected_by_source_language_category':dict(Counter('/'.join([r['source'],*group(r)]) for r in selected)),
        'selected_by_language':summarize(selected),
        'selected_total_content_tokens':sum(r['content_tokens'] for r in selected),
        'selected_total_response_tokens':sum(r['response_tokens'] for r in selected),
        'selected_llm_audit_accepted':sum(accepted(r) for r in selected),
        'selected_not_individually_audited':sum(not accepted(r) for r in selected),
        'selected_translation_directions':dict(Counter('to_'+r['candidate_language'] for r in selected if r['category']=='translation')),
        'configuration':{'seed':seed,'tokenizer':'Qwen/Qwen2.5-0.5B','max_content_tokens':1984,
            'chat_template_included':False,'balance_basis':'heuristic requested output language, example count',
            'sampling':'audit-accepted first; seeded random order within language/category',
            'selection_policy':'exclude unresolved records; no Urdu summarization category; English summarization from contextual Dolly; omit weak UltraChat classification/sentiment'},
        'unique_selected_uids':True, 'unique_normalized_selected_prompts':True,
        'all_examples_semantically_verified':all(accepted(r) for r in selected),
        'cross_corpus_leakage_checked':False, 'train_val_test_split_created':False,
        'category_balancing_applied':True,
        'selected_file_size_mb':round((output_dir/'selected.jsonl').stat().st_size/1e6,2)
    }
    write_json(output_dir/'selection_stats.json',stats)
    print(json.dumps(stats,ensure_ascii=False,indent=2))
    print('\nSUCCESS: Bilingual SFT selection complete. Splits and leakage checks are still pending.')
    return stats


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--seed', type=int, default=SEED)
    args = parser.parse_args()
    select(args.input,args.output_dir,args.seed)
