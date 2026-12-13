"""Task 7: collect and inspect Dolly and UltraChat English SFT candidates.
Run from the project root: python inspect_english_sft.py
"""
import json
import random
import hashlib
import unicodedata
from pathlib import Path
from collections import Counter

from datasets import load_dataset
from huggingface_hub import HfApi
from transformers import AutoTokenizer
from tqdm import tqdm

DOLLY_ID = 'databricks/databricks-dolly-15k'
ULTRACHAT_ID = 'HuggingFaceH4/ultrachat_200k'
MODEL_NAME = 'Qwen/Qwen2.5-0.5B'
SEED = 42
ULTRACHAT_LIMIT = 20000
SHUFFLE_BUFFER = 5000
BATCH_SIZE = 128
OUTPUT_DIR = Path('data/sft/raw')
STATS_FILE = Path('reports/sft/english_sft_inspection_stats.json')
SAMPLES_FILE = Path('reports/sft/english_sft_samples.json')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def detect_script(text):
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 'unknown'
    latin = sum('LATIN' in unicodedata.name(c, '') for c in letters)
    arabic = sum('ARABIC' in unicodedata.name(c, '') for c in letters)
    if latin / len(letters) >= .85:
        return 'latin_script'
    if arabic / len(letters) >= .85:
        return 'arabic_script'
    return 'mixed_or_other'


def normalize_for_hash(text):
    return ' '.join(unicodedata.normalize('NFC', text).split())


def hash_text(text):
    return hashlib.sha256(normalize_for_hash(text).encode('utf-8')).hexdigest()


def length_stats(values):
    if not values:
        return {}
    ordered = sorted(values)
    return {'min': ordered[0], 'max': ordered[-1],
            'mean': round(sum(ordered)/len(ordered), 2),
            'median': ordered[int((len(ordered)-1)*.50)],
            'p95': ordered[int((len(ordered)-1)*.95)],
            'p99': ordered[int((len(ordered)-1)*.99)]}


def dolly_records(dataset, revision):
    for index, row in enumerate(dataset):
        instruction = (row.get('instruction') or '').strip()
        context = (row.get('context') or '').strip()
        response = (row.get('response') or '').strip()
        prompt = instruction + '\n\nContext:\n' + context if instruction and context else instruction
        yield {'instruction': instruction, 'context': context, 'prompt': prompt,
               'response': response, 'category': row.get('category') or 'unknown',
               'source': DOLLY_ID, 'source_revision': revision, 'source_id': str(index),
               'source_split': 'train', 'language': 'en', 'license': 'CC-BY-SA-3.0'}


def ultrachat_records(dataset, revision):
    for index, row in enumerate(dataset.take(ULTRACHAT_LIMIT)):
        messages = row.get('messages') or []
        prompt = response = ''
        if len(messages) >= 2:
            first, second = messages[:2]
            if first.get('role') == 'user' and second.get('role') == 'assistant':
                prompt = (first.get('content') or '').strip()
                response = (second.get('content') or '').strip()
        yield {'instruction': prompt, 'context': '', 'prompt': prompt,
               'response': response, 'category': 'unclassified',
               'source': ULTRACHAT_ID, 'source_revision': revision,
               'source_id': row.get('prompt_id') or str(index),
               'source_split': 'train_sft', 'language': 'en', 'license': 'MIT',
               'original_message_count': len(messages)}


def inspect_records(records, name, expected_total, tokenizer, global_seen_pairs, global_seen_prompts):
    output_path = OUTPUT_DIR / f'{name}.jsonl'
    temp_path = output_path.with_suffix('.jsonl.tmp')
    category_counts, prompt_scripts, response_scripts, language_pairs = (Counter() for _ in range(4))
    prompt_lengths, response_lengths, combined_lengths = [], [], []
    seen_pairs, seen_prompts = set(), set()
    stats = Counter()
    samples, batch = [], []
    rng = random.Random(SEED)
    with temp_path.open('w', encoding='utf-8', newline='\n') as output:
        def process_batch():
            if not batch:
                return
            options = dict(add_special_tokens=False, truncation=False, return_attention_mask=False, verbose=False)
            prompt_ids = tokenizer([r['prompt'] for r in batch], **options)['input_ids']
            response_ids = tokenizer([r['response'] for r in batch], **options)['input_ids']
            for row, pids, rids in zip(batch, prompt_ids, response_ids):
                p_length, r_length = len(pids), len(rids)
                row.update(prompt_tokens=p_length, response_tokens=r_length, content_tokens=p_length+r_length)
                prompt_lengths.append(p_length)
                response_lengths.append(r_length)
                combined_lengths.append(p_length+r_length)
                stats['saved_records'] += 1
                output.write(json.dumps(row, ensure_ascii=False)+'\n')
                if len(samples) < 20:
                    samples.append(row.copy())
                else:
                    j = rng.randrange(stats['saved_records'])
                    if j < 20:
                        samples[j] = row.copy()
            batch.clear()

        for row in tqdm(records, total=expected_total, desc=f'Inspecting {name}', unit='examples'):
            stats['records_read'] += 1
            prompt, response = row['prompt'], row['response']
            if not prompt or not response:
                stats['empty_or_invalid'] += 1
                continue
            category_counts[row['category']] += 1
            p_script, r_script = detect_script(prompt), detect_script(response)
            prompt_scripts[p_script] += 1
            response_scripts[r_script] += 1
            language_pairs[f'{p_script} -> {r_script}'] += 1
            prompt_hash = hash_text(prompt)
            pair_hash = hash_text(prompt+'\n'+response)
            if prompt_hash in seen_prompts:
                stats['duplicate_prompts'] += 1
            if pair_hash in seen_pairs:
                stats['duplicate_pairs'] += 1
            if prompt_hash in global_seen_prompts and prompt_hash not in seen_prompts:
                stats['cross_source_duplicate_prompts'] += 1
            if pair_hash in global_seen_pairs and pair_hash not in seen_pairs:
                stats['cross_source_duplicate_pairs'] += 1
            seen_prompts.add(prompt_hash)
            seen_pairs.add(pair_hash)
            global_seen_prompts.add(prompt_hash)
            global_seen_pairs.add(pair_hash)
            row.update(prompt_hash=prompt_hash, pair_hash=pair_hash, prompt_script=p_script, response_script=r_script)
            if row['context']:
                stats['records_with_context'] += 1
            batch.append(row)
            if len(batch) >= BATCH_SIZE:
                process_batch()
        process_batch()
    temp_path.replace(output_path)
    result = {key: stats[key] for key in ['records_read', 'saved_records', 'empty_or_invalid', 'duplicate_prompts', 'duplicate_pairs', 'cross_source_duplicate_prompts', 'cross_source_duplicate_pairs', 'records_with_context']}
    result.update(category_distribution=dict(category_counts), prompt_script_distribution=dict(prompt_scripts),
                  response_script_distribution=dict(response_scripts), language_pair_distribution=dict(language_pairs),
                  prompt_token_lengths=length_stats(prompt_lengths), response_token_lengths=length_stats(response_lengths),
                  combined_token_lengths=length_stats(combined_lengths), total_prompt_tokens=sum(prompt_lengths),
                  total_response_tokens=sum(response_lengths), total_content_tokens=sum(combined_lengths),
                  examples_above_512_content_tokens=sum(x>512 for x in combined_lengths),
                  examples_above_1024_content_tokens=sum(x>1024 for x in combined_lengths),
                  examples_above_2048_content_tokens=sum(x>2048 for x in combined_lengths),
                  file_size_mb=round(output_path.stat().st_size/1e6, 2))
    return result, samples


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    api = HfApi()
    print('\nLoading Dolly dataset...')
    dolly_revision = api.dataset_info(DOLLY_ID).sha
    dolly = load_dataset(DOLLY_ID, revision=dolly_revision, split='train')
    print('Dolly records:', len(dolly))
    print('Dolly columns:', dolly.column_names)
    print('\nLoading UltraChat dataset...')
    ultrachat_revision = api.dataset_info(ULTRACHAT_ID).sha
    ultrachat = load_dataset(ULTRACHAT_ID, revision=ultrachat_revision, split='train_sft', streaming=True)
    ultrachat = ultrachat.shuffle(seed=SEED, buffer_size=SHUFFLE_BUFFER)
    results, all_samples = {}, {}
    global_seen_pairs, global_seen_prompts = set(), set()
    for name, records, total in [('dolly', dolly_records(dolly, dolly_revision), len(dolly)),
                                  ('ultrachat', ultrachat_records(ultrachat, ultrachat_revision), ULTRACHAT_LIMIT)]:
        results[name], all_samples[name] = inspect_records(records, name, total, tokenizer, global_seen_pairs, global_seen_prompts)
    keys = ['records_read', 'saved_records', 'empty_or_invalid', 'duplicate_prompts', 'duplicate_pairs',
            'cross_source_duplicate_prompts', 'cross_source_duplicate_pairs', 'total_content_tokens',
            'examples_above_512_content_tokens', 'examples_above_1024_content_tokens',
            'examples_above_2048_content_tokens', 'file_size_mb']
    results['total'] = {key: sum(results[n][key] for n in ['dolly', 'ultrachat']) for key in keys}
    results['configuration'] = {'tokenizer': MODEL_NAME, 'seed': SEED, 'dolly_dataset': DOLLY_ID,
                                'dolly_revision': dolly_revision, 'ultrachat_dataset': ULTRACHAT_ID,
                                'ultrachat_revision': ultrachat_revision, 'ultrachat_sample_limit': ULTRACHAT_LIMIT,
                                'ultrachat_shuffle_buffer': SHUFFLE_BUFFER,
                                'ultrachat_strategy': 'first user-assistant turn',
                                'token_counts_exclude_chat_template': True}
    for path, content in [(STATS_FILE, results), (SAMPLES_FILE, all_samples)]:
        with path.open('w', encoding='utf-8') as f:
            json.dump(content, f, indent=4, ensure_ascii=False)
    print('\n'+'='*60+'\nENGLISH SFT INSPECTION RESULTS\n'+'='*60)
    print(json.dumps(results, indent=4, ensure_ascii=False))
    for name, samples in all_samples.items():
        print(f'\nSAMPLE EXAMPLES: {name}')
        for row in samples[:3]:
            print('\nCategory:', row['category'])
            print('Instruction:', row['prompt'][:500])
            print('Response:', row['response'][:500])
            print('-'*60)
    print('\nStatistics saved:', STATS_FILE)
    print('Samples saved:', SAMPLES_FILE)
    print('Candidate datasets saved:', OUTPUT_DIR)
    print('\nSUCCESS: English SFT inspection completed.')


if __name__ == '__main__':
    main()
