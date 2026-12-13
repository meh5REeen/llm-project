
import json
import hashlib
import math
from pathlib import Path
from contextlib import ExitStack
from datetime import datetime, timezone

from datasets import load_dataset
from transformers import AutoTokenizer
from tqdm import tqdm


# ==============================
# Configuration
# ==============================

DATASET_NAME = "HuggingFaceFW/fineweb-edu"
DATASET_CONFIG = "sample-10BT"
REVISION = "v1.4.0"

MODEL_NAME = "Qwen/Qwen2.5-0.5B"

OUTPUT_DIR = Path("data/english/raw")
STATS_FILE = Path("reports/cpt/english_collection_stats.json")
URDU_STATS = Path("reports/cpt/urdu_token_stats.json")

SEED = 42
SHUFFLE_BUFFER = 5000
MIN_LANGUAGE_SCORE = 0.85
MIN_DOCUMENT_LENGTH = 100
BATCH_SIZE = 64
RESERVE = 1.02

SPLITS = ["train", "val", "test"]

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==============================
# Calculate token targets
# ==============================

with URDU_STATS.open("r", encoding="utf-8") as f:
    urdu_stats = json.load(f)

required = {
    split: urdu_stats["english_replay_targets"]
    [split]["25_percent_english"]
    for split in SPLITS
}

targets = {
    split: math.ceil(required[split] * RESERVE)
    for split in SPLITS
}

stats = {
    split: {
        "documents": 0,
        "tokens": 0,
        "words": 0,
        "text_bytes": 0
    }
    for split in SPLITS
}

seen_hashes = set()


# ==============================
# Helper functions
# ==============================

def text_hash(text):
    normalized = " ".join(text.split())

    return hashlib.sha256(
        normalized.encode("utf-8")
    ).hexdigest()


def assign_split(doc_hash):
    bucket = int(doc_hash[:16], 16) % 10000

    if bucket < 9800:
        return "train"
    elif bucket < 9900:
        return "val"
    else:
        return "test"


def update_stats(split, record):
    stats[split]["documents"] += 1
    stats[split]["tokens"] += record["tokens"]
    stats[split]["words"] += record["words"]
    stats[split]["text_bytes"] += len(
        record["text"].encode("utf-8")
    )


def is_complete():
    return all(
        stats[s]["tokens"] >= targets[s]
        for s in SPLITS
    )


def save_stats():
    result = {
        "dataset": DATASET_NAME,
        "configuration": DATASET_CONFIG,
        "revision": REVISION,
        "tokenizer": MODEL_NAME,
        "seed": SEED,
        "updated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "required_tokens": required,
        "collection_targets": targets,
        "splits": stats,
        "collection_complete": is_complete(),
        "total": {
            key: sum(
                stats[s][key] for s in SPLITS
            )
            for key in [
                "documents",
                "tokens",
                "words",
                "text_bytes"
            ]
        }
    }

    with STATS_FILE.open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(result, f, indent=4)


# ==============================
# Resume previous collection
# ==============================

for split in SPLITS:
    path = OUTPUT_DIR / f"{split}.jsonl"

    if path.exists():
        print(f"Recovering existing {split} data...")

        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue

                record = json.loads(line)

                seen_hashes.add(record["sha256"])
                update_stats(split, record)

print("\nCollection targets:")

for split in SPLITS:
    print(
        f"{split}: "
        f"{stats[split]['tokens']:,} / "
        f"{targets[split]:,} tokens"
    )

if is_complete():
    save_stats()
    print("\nCollection is already complete.")
    raise SystemExit(0)


# ==============================
# Load tokenizer and dataset
# ==============================

print("\nLoading Qwen tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)

print("Loading FineWeb-Edu stream...")

dataset = load_dataset(
    DATASET_NAME,
    name=DATASET_CONFIG,
    revision=REVISION,
    split="train",
    streaming=True
)

dataset = dataset.shuffle(
    seed=SEED,
    buffer_size=SHUFFLE_BUFFER
)


# ==============================
# Streaming collection
# ==============================

with ExitStack() as stack:

    files = {
        split: stack.enter_context(
            (OUTPUT_DIR / f"{split}.jsonl").open(
                "a",
                encoding="utf-8",
                newline="\n"
            )
        )
        for split in SPLITS
    }

    progress = stack.enter_context(
        tqdm(
            total=sum(targets.values()),
            initial=sum(
                min(stats[s]["tokens"], targets[s])
                for s in SPLITS
            ),
            unit="tok",
            unit_scale=True,
            desc="English replay"
        )
    )

    batch = []

    def process_batch():
        if not batch:
            return

        encoded = tokenizer(
            [item["text"] for item in batch],
            add_special_tokens=False,
            truncation=False,
            return_attention_mask=False,
            verbose=False
        )

        for item, ids in zip(
            batch, encoded["input_ids"]
        ):
            doc_hash = item["sha256"]
            split = item["split"]

            if doc_hash in seen_hashes:
                continue

            if stats[split]["tokens"] >= targets[split]:
                continue

            previous = min(
                stats[split]["tokens"],
                targets[split]
            )

            # Include one EOS token per document
            item["tokens"] = len(ids) + 1
            item["words"] = len(item["text"].split())

            files[split].write(
                json.dumps(
                    item,
                    ensure_ascii=False
                ) + "\n"
            )

            seen_hashes.add(doc_hash)
            update_stats(split, item)

            current = min(
                stats[split]["tokens"],
                targets[split]
            )

            progress.update(current - previous)

        batch.clear()

        progress.set_postfix({
            "train": f"{stats['train']['tokens']/1e6:.2f}M",
            "val": f"{stats['val']['tokens']/1e6:.2f}M",
            "test": f"{stats['test']['tokens']/1e6:.2f}M"
        })

    try:
        for example in dataset:

            if is_complete():
                break

            text = (example.get("text") or "").strip()

            if len(text) < MIN_DOCUMENT_LENGTH:
                continue

            if example.get("language") != "en":
                continue

            language_score = float(
                example.get("language_score") or 0
            )

            if language_score < MIN_LANGUAGE_SCORE:
                continue

            if "<|endoftext|>" in text:
                continue

            doc_hash = text_hash(text)

            if doc_hash in seen_hashes:
                continue

            split = assign_split(doc_hash)

            if stats[split]["tokens"] >= targets[split]:
                continue

            batch.append({
                "text": text,
                "language": "en",
                "source": "fineweb-edu",
                "source_id": example.get("id"),
                "url": example.get("url"),
                "date": example.get("date"),
                "dump": example.get("dump"),
                "language_score": language_score,
                "educational_score": example.get("score"),
                "sha256": doc_hash,
                "split": split
            })

            if len(batch) >= BATCH_SIZE:
                process_batch()

        process_batch()

    except KeyboardInterrupt:
        print("\nCollection interrupted by user.")

    finally:
        for file in files.values():
            file.flush()

        save_stats()


# ==============================
# Final results
# ==============================

print("\n" + "=" * 60)
print("ENGLISH REPLAY COLLECTION RESULTS")
print("=" * 60)

for split in SPLITS:
    print(f"\n{split.upper()}")

    for key, value in stats[split].items():
        print(f"{key}: {value:,}")

    print(f"Target tokens: {targets[split]:,}")

print("\nTotal documents:", sum(
    stats[s]["documents"] for s in SPLITS
))

print("Total tokens:", sum(
    stats[s]["tokens"] for s in SPLITS
))

print("Collection complete:", is_complete())
print("Statistics saved to:", STATS_FILE)
print("Data saved to:", OUTPUT_DIR)