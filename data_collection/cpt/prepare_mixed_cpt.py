
import json
import argparse
from pathlib import Path

from transformers import AutoTokenizer
from tqdm import tqdm


# ==============================
# Configuration
# ==============================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--urdu-dir",
    default="data/urdu"
)

args = parser.parse_args()

URDU_DIR = Path(args.urdu_dir)
ENGLISH_DIR = Path("data/english/cleaned")
OUTPUT_DIR = Path("data/mixed_cpt")

URDU_STATS = Path("reports/cpt/urdu_token_stats.json")
ENGLISH_STATS = Path("reports/cpt/english_cleaning_stats.json")
STATS_FILE = Path("reports/cpt/mixed_cpt_stats.json")

MODEL_NAME = "Qwen/Qwen2.5-0.5B"

DELIMITER = "<|endoftext|>"
BATCH_SIZE = 64
TARGET_ENGLISH_RATIO = 0.25

SPLITS = ["train", "val", "test"]

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==============================
# Load statistics
# ==============================

with URDU_STATS.open("r", encoding="utf-8") as f:
    urdu_stats = json.load(f)

with ENGLISH_STATS.open("r", encoding="utf-8") as f:
    english_stats = json.load(f)

for split in SPLITS:

    urdu_path = URDU_DIR / f"{split}.txt"
    english_path = ENGLISH_DIR / f"{split}.jsonl"

    if not urdu_path.exists():
        raise FileNotFoundError(urdu_path)

    if not english_path.exists():
        raise FileNotFoundError(english_path)

    target = urdu_stats[
        "english_replay_targets"
    ][split]["25_percent_english"]

    if english_stats[split]["cleaned_tokens"] < target:
        raise ValueError(
            f"Insufficient English tokens in {split}"
        )


tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)


# ==============================
# Read Urdu documents
# ==============================

def read_urdu_documents(path):

    buffer = ""

    with path.open("r", encoding="utf-8") as f:

        for line in f:

            buffer += line

            while DELIMITER in buffer:

                document, buffer = buffer.split(
                    DELIMITER, 1
                )

                document = document.strip()

                if document:
                    yield document

        if buffer.strip():
            yield buffer.strip()


# ==============================
# Tokenize Urdu in batches
# ==============================

def urdu_records(path):

    batch = []

    def encode_batch(documents):

        encoded = tokenizer(
            documents,
            add_special_tokens=False,
            truncation=False,
            return_attention_mask=False,
            verbose=False
        )

        for text, ids in zip(
            documents,
            encoded["input_ids"]
        ):

            yield {
                "text": text,
                "language": "ur",
                "tokens": len(ids) + 1
            }

    for document in read_urdu_documents(path):

        batch.append(document)

        if len(batch) >= BATCH_SIZE:

            yield from encode_batch(batch)
            batch.clear()

    if batch:
        yield from encode_batch(batch)


# ==============================
# Select English replay documents
# ==============================

def english_records(path, target_tokens):

    selected_tokens = 0

    with path.open("r", encoding="utf-8") as f:

        for line in f:

            if selected_tokens >= target_tokens:
                break

            if not line.strip():
                continue

            record = json.loads(line)

            tokens = int(record["tokens"])

            if tokens <= 0:
                raise ValueError("Invalid token count")

            selected_tokens += tokens

            yield {
                "text": record["text"],
                "language": "en",
                "source": record.get("source"),
                "source_id": record.get("source_id"),
                "url": record.get("url"),
                "tokens": tokens
            }


# ==============================
# Mix one dataset split
# ==============================

def mix_split(split):

    urdu_path = URDU_DIR / f"{split}.txt"
    english_path = ENGLISH_DIR / f"{split}.jsonl"

    output_path = OUTPUT_DIR / f"{split}.jsonl"
    temp_path = OUTPUT_DIR / f"{split}.tmp"

    urdu_target = urdu_stats[split]["tokens"]

    english_target = urdu_stats[
        "english_replay_targets"
    ][split]["25_percent_english"]

    urdu_iterator = iter(
        urdu_records(urdu_path)
    )

    english_iterator = iter(
        english_records(
            english_path,
            english_target
        )
    )

    urdu_item = next(urdu_iterator, None)
    english_item = next(english_iterator, None)

    counts = {
        "urdu_documents": 0,
        "english_documents": 0,
        "urdu_tokens": 0,
        "english_tokens": 0,
        "urdu_words": 0,
        "english_words": 0
    }

    with temp_path.open(
        "w",
        encoding="utf-8",
        newline="\n"
    ) as output, tqdm(
        total=urdu_target + english_target,
        desc=f"Mixing {split}",
        unit="tok",
        unit_scale=True
    ) as progress:

        while (
            urdu_item is not None
            or english_item is not None
        ):

            # Compare progress relative to
            # each language's target budget.

            urdu_progress = (
                counts["urdu_tokens"]
                / urdu_target
            )

            english_progress = (
                counts["english_tokens"]
                / english_target
            )

            choose_urdu = (
                urdu_item is not None
                and (
                    english_item is None
                    or urdu_progress <= english_progress
                )
            )

            if choose_urdu:

                item = urdu_item
                language = "urdu"

                urdu_item = next(
                    urdu_iterator, None
                )

            else:

                item = english_item
                language = "english"

                english_item = next(
                    english_iterator, None
                )

            item["split"] = split

            output.write(
                json.dumps(
                    item,
                    ensure_ascii=False
                ) + "\n"
            )

            counts[f"{language}_documents"] += 1

            counts[f"{language}_tokens"] += (
                item["tokens"]
            )

            counts[f"{language}_words"] += len(
                item["text"].split()
            )

            progress.update(item["tokens"])


    # ==============================
    # Verify the completed split
    # ==============================

    counts["total_documents"] = (
        counts["urdu_documents"]
        + counts["english_documents"]
    )

    counts["total_tokens"] = (
        counts["urdu_tokens"]
        + counts["english_tokens"]
    )

    counts["urdu_percent"] = round(
        100 * counts["urdu_tokens"]
        / counts["total_tokens"],
        4
    )

    counts["english_percent"] = round(
        100 * counts["english_tokens"]
        / counts["total_tokens"],
        4
    )

    counts["unused_english_tokens"] = (
        english_stats[split]["cleaned_tokens"]
        - counts["english_tokens"]
    )

    # Ensure all Urdu documents were preserved.

    if counts["urdu_documents"] != urdu_stats[
        split
    ]["documents"]:

        raise ValueError(
            f"Urdu document count mismatch: {split}"
        )

    if counts["urdu_tokens"] != urdu_target:

        raise ValueError(
            f"Urdu token count mismatch: {split}"
        )

    # Ensure the English budget was reached.

    if counts["english_tokens"] < english_target:

        raise ValueError(
            f"English token target not reached: {split}"
        )

    # Allow minor deviation to preserve whole
    # documents rather than truncating sentences.

    ratio_error = abs(
        counts["english_percent"]
        - TARGET_ENGLISH_RATIO * 100
    )

    if ratio_error > 0.05:

        raise ValueError(
            f"Language ratio mismatch: {split}"
        )

    # Publish the file only after verification.

    temp_path.replace(output_path)

    counts["file_size_mb"] = round(
        output_path.stat().st_size / 1_000_000,
        2
    )

    counts["verified"] = True

    return counts


# ==============================
# Process all dataset splits
# ==============================

results = {}

for split in SPLITS:

    print(f"\nPreparing {split.upper()}...")

    results[split] = mix_split(split)

    print(
        json.dumps(
            results[split],
            indent=4
        )
    )


# ==============================
# Overall dataset statistics
# ==============================

total = {}

for key in [
    "urdu_documents",
    "english_documents",
    "total_documents",
    "urdu_tokens",
    "english_tokens",
    "total_tokens",
    "urdu_words",
    "english_words",
    "unused_english_tokens",
    "file_size_mb"
]:

    total[key] = sum(
        results[s][key]
        for s in SPLITS
    )

total["urdu_percent"] = round(
    100 * total["urdu_tokens"]
    / total["total_tokens"],
    4
)

total["english_percent"] = round(
    100 * total["english_tokens"]
    / total["total_tokens"],
    4
)

total["all_splits_verified"] = all(
    results[s]["verified"]
    for s in SPLITS
)

results["total"] = total

results["configuration"] = {
    "tokenizer": MODEL_NAME,
    "target_urdu_percent": 75,
    "target_english_percent": 25,
    "mixture_strategy": "token-aware interleaving",
    "token_count_includes_one_eos_per_document": True,
    "output_format": "jsonl"
}

with STATS_FILE.open(
    "w", encoding="utf-8"
) as f:

    json.dump(
        results,
        f,
        indent=4
    )

print("\n" + "=" * 60)
print("FINAL BILINGUAL CPT DATASET")
print("=" * 60)

print(
    json.dumps(
        results,
        indent=4
    )
)

print("\nDataset saved to:", OUTPUT_DIR)
print("Statistics saved to:", STATS_FILE)

print(
    "\nSUCCESS: All CPT splits prepared and verified."
)
