"""Task 8: local SFT structural filtering and stratified semantic audit.
Run from project root. No model training or paid API.
"""
import argparse
import csv
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path('data/sft')
OUT = ROOT / 'quality_review'
INPUTS = [ROOT/'urdu_curation/candidates.jsonl',
          ROOT/'raw/dolly.jsonl', ROOT/'raw/ultrachat.jsonl']
MODEL = 'Qwen/Qwen2.5-0.5B'
MAX_CONTENT = 1984
SEED = 42
BATCH = 128
AUDIT_PER_GROUP = 8
SPECIAL = re.compile(r'<\|[^|\n]+\|>')
CONTROL = re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ufeff]')
DOLLY_MAP = {'closed_qa':'qa','open_qa':'qa','general_qa':'qa',
             'classification':'classification','information_extraction':'information_extraction',
             'brainstorming':'generation','creative_writing':'generation','summarization':'summarization'}
MIN_RESPONSE = {'classification':1,'sentiment':1,'qa':1,'information_extraction':1,
                'reasoning':5,'generation':10,'ethics':5,'summarization':10,'translation':1}
PATTERNS = [
    ('summarization', r'\b(?:summari[sz]e|write (?:a|the) summary|provide (?:a|the) summary|give (?:a|the) summary|condense the)\b'),
    ('translation', r'\b(?:translate|translation of)\b'),
    ('sentiment', r'\b(?:sentiment analysis|classify the sentiment|determine the sentiment)\b'),
    ('classification', r'\b(?:classify|categorize|categorise)\b'),
    ('information_extraction', r'\b(?:extract|identify and list)\b'),
    ('reasoning', r'\b(?:solve|calculate|compute|work out)\b'),
    ('generation', r'\b(?:write|compose|draft|create)\s+(?:me\s+)?(?:a|an|the)\s+(?:story|poem|email|letter|essay|script|speech|dialogue|article)\b'),
    ('qa', r'^\s*(?:what|why|who|when|where|which|how|can you explain|explain)\b'),
]

def clean(s):
    if not isinstance(s, str):
        raise ValueError('Expected string content')
    return CONTROL.sub('', unicodedata.normalize('NFC',s).replace('\r\n','\n').replace('\r','\n')).strip()

def hash_text(s):
    return hashlib.sha256(' '.join(clean(s).split()).encode('utf-8')).hexdigest()

def pair_hash(p,r):
    return hashlib.sha256((hash_text(p)+hash_text(r)).encode('ascii')).hexdigest()

def scripts(s):
    names = [unicodedata.name(c,'') for c in s if c.isalpha()]
    n = len(names)
    return (sum('ARABIC' in x for x in names)/max(n,1),
            sum('LATIN' in x for x in names)/max(n,1), n)

def classify(prompt):
    for category, pattern in PATTERNS:
        if re.search(pattern,prompt,re.I): return category
    return 'general_instruction'

def read_jsonl(path):
    with path.open(encoding='utf-8') as f:
        for n,line in enumerate(f,1):
            if line.strip():
                try: yield json.loads(line)
                except ValueError as e: raise ValueError(f'{path}:{n}: {e}') from e

def write_jsonl(path, rows):
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w',encoding='utf-8',newline='\n') as f:
        for row in rows: f.write(json.dumps(row,ensure_ascii=False)+'\n')
    tmp.replace(path)

def write_json(path, data):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    tmp.replace(path)

def standardize(raw):
    row = dict(raw)
    if 'messages' in raw:
        messages=raw['messages']
        if len(messages)!=2 or [m.get('role') for m in messages]!=['user','assistant']:
            raise ValueError('Unexpected conversation format')
        p,r=[clean(m['content']) for m in messages]
    else:
        p,r=clean(raw['prompt']),clean(raw['response'])
    source=raw['source']
    original_category=raw['category']
    lang=raw.get('candidate_language',raw.get('language'))
    category=original_category
    if 'databricks-dolly' in source:
        category=DOLLY_MAP.get(category,category)
    elif 'ultrachat' in source.lower():
        category=classify(p)
    uid=hashlib.sha256(json.dumps([source,raw.get('source_revision'),raw.get('source_split'),str(raw['source_id'])],ensure_ascii=False).encode()).hexdigest()
    row.update(uid=uid, messages=[{'role':'user','content':p},{'role':'assistant','content':r}],
               original_category=original_category,category=category,candidate_language=lang,
               category_method=('heuristic' if 'ultrachat' in source.lower() else 'source_or_mapping'),
               prompt_hash=hash_text(p),pair_hash=pair_hash(p,r))
    # Avoid duplicate text fields in the standardized files; context stays in messages.
    for key in ('instruction','prompt','response'): row.pop(key,None)
    return row

def structural_flags(row):
    p,r=[m['content'] for m in row['messages']]
    c,lang=row['category'],row['candidate_language']
    if not p or not r: return 'empty',[]
    if SPECIAL.search(p) or SPECIAL.search(r): return 'special_token',[]
    if row['content_tokens']>MAX_CONTENT: return 'over_length',[]
    flags=[]
    if lang not in ('ur','en'): flags.append('unknown_output_language')
    pa,pl,pn=scripts(p); ra,rl,rn=scripts(r)
    # Translation prompts can include both languages. Preserve prior verified direction.
    if c=='translation':
        if row.get('requested_output_language') not in ('ur','en'):
            flags.append('translation_direction_needs_review')
    elif lang=='en' and (not pn or pl<.85): flags.append('prompt_script_review')
    elif lang=='ur' and (not pn or pa<.70): flags.append('prompt_script_review')
    if not rn: flags.append('nonalphabetic_response_review')
    elif (lang=='en' and rl<.85) or (lang=='ur' and ra<.70): flags.append('response_script_review')
    if row['response_tokens']<MIN_RESPONSE.get(c,2): flags.append('short_response_review')
    if row['prompt_hash']==hash_text(r): flags.append('prompt_equals_response')
    return None,flags

def csv_safe(s):
    s=str(s)
    # Prevent spreadsheet formula execution for externally sourced text.
    return "'"+s if s.lstrip().startswith(('=','+','-','@')) else s

def group_key(row):
    return (row['source'],row['candidate_language'],row['category'])

def counts(rows):
    return dict(Counter('/'.join(group_key(r)) for r in rows))

def prepare(local_tokenizer=None):
    from tqdm import tqdm
    for path in INPUTS:
        if not path.is_file(): raise FileNotFoundError(path)
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'semantic_audit.csv').exists():
        raise SystemExit('Audit already exists. Do not overwrite your review. Use --apply-audit, or back up/rename quality_review before a fresh run.')
    if local_tokenizer:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(local_tokenizer))
        def tokenizer(texts, **opts):
            return {"input_ids": [e.ids for e in tok.encode_batch_fast(texts, add_special_tokens=False)]}
    else:
        from transformers import AutoTokenizer
        tokenizer=AutoTokenizer.from_pretrained(MODEL)
    all_rows=[]; rejected=[]; review=[]; eligible=[]
    seen_uid=set(); stats=Counter(); per_source=defaultdict(Counter)
    for path in INPUTS:
        for raw in read_jsonl(path):
            row=standardize(raw)
            if row['uid'] in seen_uid:
                raise ValueError('Duplicate source identity: '+row['uid'])
            seen_uid.add(row['uid']); all_rows.append(row)
    opts=dict(add_special_tokens=False,truncation=False,return_attention_mask=False,verbose=False)
    for i in tqdm(range(0,len(all_rows),BATCH),desc='Filtering SFT candidates',unit='batch'):
        batch=all_rows[i:i+BATCH]
        pids=tokenizer([r['messages'][0]['content'] for r in batch],**opts)['input_ids']
        rids=tokenizer([r['messages'][1]['content'] for r in batch],**opts)['input_ids']
        for row,p,r in zip(batch,pids,rids):
            row.update(prompt_tokens=len(p),response_tokens=len(r),content_tokens=len(p)+len(r))
            stats['read']+=1; per_source[row['source']]['read']+=1
            reason,flags=structural_flags(row)
            if reason:
                row.update(status='rejected',rejection_reason=reason); rejected.append(row)
            elif flags:
                row.update(status='pending_review',review_flags=flags); review.append(row)
            else: eligible.append(row)
    # Detect duplicates across the full structurally usable pool, including flagged rows.
    groups=defaultdict(list)
    for row in eligible+review: groups[row['prompt_hash']].append(row)
    accepted=[]; final_review=[]
    for group in groups.values():
        if len({r['pair_hash'] for r in group})>1:
            for r in group:
                r.update(status='pending_review',review_flags=sorted(set(r.get('review_flags',[])+['same_prompt_different_responses'])))
                final_review.append(r)
        else:
            # Same prompt and answer: prefer a record without quality flags.
            group.sort(key=lambda r: bool(r.get('review_flags')))
            first,*duplicates=group
            if first.get('review_flags'): final_review.append(first)
            else:
                first.update(status='automatic_pass_not_semantically_verified',review_flags=[],semantic_review='not_reviewed')
                accepted.append(first)
            for r in duplicates:
                r.update(status='rejected',rejection_reason='duplicate_pair'); rejected.append(r)
    assert len(accepted)+len(final_review)+len(rejected)==len(all_rows)
    for status,rows in [('automatic_pass',accepted),('pending_review',final_review),('rejected',rejected)]:
        stats[status]=len(rows)
        for row in rows: per_source[row['source']][status]+=1
    write_jsonl(OUT/'candidates.jsonl',accepted)
    write_jsonl(OUT/'review_queue.jsonl',final_review)
    write_jsonl(OUT/'rejected.jsonl',rejected)
    # Random stratified audit of the *eligible* pool, not of already excluded rows.
    strata=defaultdict(list)
    for row in accepted: strata[group_key(row)].append(row)
    rng=random.Random(SEED); audit=[]
    for k,rows in sorted(strata.items()): audit.extend(rng.sample(rows,min(AUDIT_PER_GROUP,len(rows))))
    write_jsonl(OUT/'semantic_audit.jsonl',audit)
    with (OUT/'semantic_audit.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f); w.writerow(['uid','source','language','category','instruction','response','decision','notes'])
        for row in audit:
            p,r=[m['content'] for m in row['messages']]
            w.writerow([row['uid'],row['source'],row['candidate_language'],row['category'],csv_safe(p),csv_safe(r),'',''])
    result={'configuration':{'seed':SEED,'tokenizer':MODEL,'max_content_tokens':MAX_CONTENT,'chat_template_included':False,'audit_per_source_language_category':AUDIT_PER_GROUP},
            'counts':dict(stats),'by_source':{k:dict(v) for k,v in per_source.items()},
            'rejection_reasons':dict(Counter(r['rejection_reason'] for r in rejected)),
            'review_flags':dict(Counter(flag for r in final_review for flag in r.get('review_flags',[]))),
            'eligible_by_language':dict(Counter(r['candidate_language'] for r in accepted)),
            'eligible_by_language_category':dict(Counter(r['candidate_language']+'/'+r['category'] for r in accepted)),
            'eligible_by_source_language_category':counts(accepted),'audit_sample_size':len(audit),'audit_strata':counts(audit),
            'semantic_audit_completed':False,'all_examples_semantically_verified':False,'cross_corpus_leakage_checked':False,
            'previous_urdu_review_queue_included':False,'category_balancing_applied':False}
    write_json(OUT/'quality_stats.json',result)
    print(json.dumps(result,indent=2,ensure_ascii=False)); print('\nAutomatic filtering complete. Review semantic_audit.csv next.')

def apply_audit():
    audit={r['uid']:r for r in read_jsonl(OUT/'semantic_audit.jsonl')}
    decisions={}
    with (OUT/'semantic_audit.csv').open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            uid=row['uid'].strip(); decision=row['decision'].strip().lower(); notes=row.get('notes','').strip()
            if uid not in audit or uid in decisions: raise ValueError('Unexpected or repeated audit UID: '+uid)
            if decision not in {'accept','reject','unsure'}: raise ValueError('Fill each decision with accept, reject or unsure: '+uid)
            if decision!='accept' and not notes: raise ValueError('Add a reason for reject/unsure: '+uid)
            decisions[uid]=(decision,notes)
    if set(decisions)!=set(audit): raise ValueError('Audit CSV has missing rows')
    groups=defaultdict(Counter); outcomes=Counter(); kept=[]; excluded=[]; seen=set()
    for row in read_jsonl(OUT/'candidates.jsonl'):
        uid=row['uid']
        if uid in decisions:
            seen.add(uid); decision,notes=decisions[uid]
            row['semantic_review']=decision; row['semantic_review_notes']=notes
            groups['/'.join(group_key(row))][decision]+=1; outcomes[decision]+=1
            if decision!='accept': excluded.append(row); continue
            row['status']='manually_accepted'
        kept.append(row)
    if seen!=set(audit): raise ValueError('Audit sample does not match candidate file')
    write_jsonl(OUT/'audited_candidates.jsonl',kept)
    write_jsonl(OUT/'audit_excluded.jsonl',excluded)
    stats={'audit_sample_size':len(audit),'audit_decisions':dict(outcomes),'by_stratum':{k:dict(v) for k,v in groups.items()},
           'audited_sample_acceptance_percent':round(100*outcomes['accept']/max(1,len(audit)),2),
           'remaining_candidates':len(kept),'unreviewed_candidates':len(kept)-outcomes['accept'],
           'eligible_by_language_category':dict(Counter(r['candidate_language']+'/'+r['category'] for r in kept)),
           'semantic_audit_completed':True,'all_examples_semantically_verified':False}
    write_json(OUT/'semantic_audit_stats.json',stats); print(json.dumps(stats,indent=2,ensure_ascii=False))

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--apply-audit',action='store_true'); parser.add_argument('--tokenizer',type=Path)
    parser.add_argument('--sft',type=Path,default=ROOT)
    parser.add_argument('--out',type=Path,default=OUT)
    args=parser.parse_args()
    INPUTS=[args.sft / path.relative_to(ROOT) for path in INPUTS]
    OUT=args.out
    if args.apply_audit: apply_audit()
    else: prepare(args.tokenizer)
