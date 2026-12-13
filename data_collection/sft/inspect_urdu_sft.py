
import json
import re
import random

from collections import Counter, defaultdict
from pathlib import Path

from datasets import load_dataset
from transformers import AutoTokenizer
from tqdm import tqdm


# ==============================
# Configuration
# ==============================

DATASET_NAME = "large-traversaal/urdu-instruct"
MODEL_NAME = "Qwen/Qwen2.5-0.5B"

SEED = 42
BATCH_SIZE = 128

STATS_FILE = Path("reports/sft/urdu_sft_inspection_stats.json")
SAMPLES_FILE = Path("reports/sft/urdu_sft_samples.json")

random.seed(SEED)


# ==============================
# Load dataset and tokenizer
# ==============================

print("Loading Urdu-Instruct dataset...")

dataset = load_dataset(DATASET_NAME)

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)

print("\nDataset structure:")
print(dataset)

print("\nAvailable splits:", list(dataset.keys()))

for split in dataset:
    print(f"{split}: {len(dataset[split]):,} examples")

print("\nColumns:", dataset["train"].column_names)


# ==============================
# Script-based language analysis
# ==============================

ARABIC_RE = re.compile(
    r"[\u0600-\u06FF\u0750-\u077F"
    r"\u08A0-\u08FF]"
)

LATIN_RE = re.compile(r"[A-Za-z]")


def detect_language(text):

    letters = [
        char for char in text
        if char.isalpha()
    ]

    arabic = sum(
        bool(ARABIC_RE.fullmatch(char))
        for char in letters
    )

    latin = sum(
        bool(LATIN_RE.fullmatch(char))
        for char in letters
    )

    total = len(letters)

    if total == 0:
        return "unknown"

    arabic_ratio = arabic / total
    latin_ratio = latin / total

    if arabic_ratio >= 0.85:
        return "urdu_script"

    if latin_ratio >= 0.85:
        return "latin_script"

    if arabic_ratio > 0 and latin_ratio > 0:
        return "mixed_script"

    return "other"


# ==============================
# Inspect training examples
# ==============================

category_counts = Counter()
instruction_languages = Counter()
response_languages = Counter()
language_pairs = Counter()

seen_pairs = set()
seen_prompts = set()

empty_records = 0
duplicate_pairs = 0
duplicate_prompts = 0

instruction_lengths = []
response_lengths = []

total_instruction_tokens = 0
total_response_tokens = 0

category_indices = defaultdict(list)

train = dataset["train"]


for start in tqdm(
    range(0, len(train), BATCH_SIZE),
    desc="Analyzing Urdu SFT",
    unit="batch"
):

    batch = train[start:start + BATCH_SIZE]

    instructions = []
    responses = []

    for index, (instruction, response, category) in enumerate(
        zip(
            batch["instruction"],
            batch["output"],
            batch["category"]
        )
    ):

        instruction = (instruction or "").strip()
        response = (response or "").strip()

        category = str(category or "unknown").lower()

        if not instruction or not response:
            empty_records += 1
            continue

        category_counts[category] += 1

        prompt_lang = detect_language(instruction)
        response_lang = detect_language(response)

        instruction_languages[prompt_lang] += 1
        response_languages[response_lang] += 1

        language_pairs[
            f"{prompt_lang} -> {response_lang}"
        ] += 1

        normalized_prompt = " ".join(
            instruction.split()
        )

        normalized_response = " ".join(
            response.split()
        )

        pair = (
            normalized_prompt,
            normalized_response
        )

        if pair in seen_pairs:
            duplicate_pairs += 1

        if normalized_prompt in seen_prompts:
            duplicate_prompts += 1

        seen_pairs.add(pair)
        seen_prompts.add(normalized_prompt)

        category_indices[category].append(
            start + index
        )

        instructions.append(instruction)
        responses.append(response)

    if not instructions:
        continue

    encoded_instructions = tokenizer(
        instructions,
        add_special_tokens=False,
        truncation=False,
        verbose=False
    )["input_ids"]

    encoded_responses = tokenizer(
        responses,
        add_special_tokens=False,
        truncation=False,
        verbose=False
    )["input_ids"]

    for ids in encoded_instructions:

        instruction_lengths.append(len(ids))
        total_instruction_tokens += len(ids)

    for ids in encoded_responses:

        response_lengths.append(len(ids))
        total_response_tokens += len(ids)


# ==============================
# Length statistics
# ==============================

def summarize_lengths(lengths):

    if not lengths:
        return {}

    ordered = sorted(lengths)

    def percentile(p):
        index = int(
            (len(ordered) - 1) * p
        )
        return ordered[index]

    return {
        "min": min(ordered),
        "max": max(ordered),
        "mean": round(
            sum(ordered) / len(ordered), 2
        ),
        "median": percentile(0.50),
        "p95": percentile(0.95),
        "p99": percentile(0.99)
    }


# ==============================
# Representative samples
# ==============================

samples = []

print("\n" + "=" * 60)
print("REPRESENTATIVE EXAMPLES")
print("=" * 60)

for category, indices in sorted(
    category_indices.items()
):

    selected = random.sample(
        indices,
        min(3, len(indices))
    )

    for index in selected:

        row = train[index]

        sample = {
            "index": index,
            "category": category,
            "instruction": row["instruction"],
            "response": row["output"],
            "instruction_language": detect_language(
                row["instruction"]
            ),
            "response_language": detect_language(
                row["output"]
            )
        }

        samples.append(sample)

        print(f"\nCategory: {category}")

        print(
            "Instruction:",
            row["instruction"]
        )

        print(
            "Response:",
            row["output"]
        )

        print("-" * 60)


# ==============================
# Save inspection statistics
# ==============================

results = {
    "dataset": DATASET_NAME,
    "tokenizer": MODEL_NAME,
    "seed": SEED,

    "splits": {
        split: len(dataset[split])
        for split in dataset
    },

    "training_examples": len(train),

    "empty_records": empty_records,

    "duplicate_instruction_response_pairs":
        duplicate_pairs,

    "duplicate_instructions":
        duplicate_prompts,

    "category_distribution":
        dict(category_counts),

    "instruction_language_distribution":
        dict(instruction_languages),

    "response_language_distribution":
        dict(response_languages),

    "language_pair_distribution":
        dict(language_pairs),

    "instruction_token_lengths":
        summarize_lengths(instruction_lengths),

    "response_token_lengths":
        summarize_lengths(response_lengths),

    "total_instruction_tokens":
        total_instruction_tokens,

    "total_response_tokens":
        total_response_tokens,

    "total_content_tokens":
        total_instruction_tokens
        + total_response_tokens
}


with STATS_FILE.open(
    "w", encoding="utf-8"
) as f:

    json.dump(
        results,
        f,
        indent=4,
        ensure_ascii=False
    )


with SAMPLES_FILE.open(
    "w", encoding="utf-8"
) as f:

    json.dump(
        samples,
        f,
        indent=4,
        ensure_ascii=False
    )


print("\n" + "=" * 60)
print("URDU SFT INSPECTION RESULTS")
print("=" * 60)

print(
    json.dumps(
        results,
        indent=4,
        ensure_ascii=False
    )
)

print("\nStatistics saved:", STATS_FILE)
print("Samples saved:", SAMPLES_FILE)

print("\nSUCCESS: Urdu SFT dataset inspected.")
