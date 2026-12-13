
import json
import re
import hashlib
import unicodedata

from pathlib import Path
from collections import Counter

from transformers import AutoTokenizer
from tqdm import tqdm


# ==============================
# Configuration
# ==============================

INPUT_DIR = Path("data/english/raw")
OUTPUT_DIR = Path("data/english/cleaned")

STATS_FILE = Path("reports/cpt/english_cleaning_stats.json")
URDU_STATS = Path("reports/cpt/urdu_token_stats.json")

MODEL_NAME = "Qwen/Qwen2.5-0.5B"

MIN_CHARS = 100
MIN_WORDS = 20
MIN_LATIN_RATIO = 0.85
BATCH_SIZE = 64

SPLITS = ["train", "val", "test"]

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)

with URDU_STATS.open("r", encoding="utf-8") as f:
    urdu_stats = json.load(f)


# ==============================
# Cleaning patterns
# ==============================

URL_RE = re.compile(
    r"https?://\S+|www\.\S+",
    re.IGNORECASE
)

EMAIL_RE = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+"
    r"\.[A-Za-z]{2,}\b"
)

HTML_RE = re.compile(
    r"</?(?:div|span|p|br|a|img|strong|"
    r"em|li|ul|ol|h[1-6]|table|tr|td)"
    r"(?:\s[^<>]*)?\s*/?>",
    re.IGNORECASE
)

INVISIBLE_RE = re.compile(
    r"[\u200b-\u200f\u202a-\u202e"
    r"\u2060-\u206f\ufeff\u00ad]"
)

CONTROL_RE = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f"
    r"\x7f-\x9f]"
)

SPECIAL_RE = re.compile(r"<\|[^|\n]+\|>")

LETTER_RE = re.compile(r"[^\W\d_]", re.UNICODE)


# ==============================
# Text cleaning
# ==============================

def clean_text(text):

    text = unicodedata.normalize("NFC", text)

    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    text = INVISIBLE_RE.sub("", text)
    text = CONTROL_RE.sub("", text)

    text = text.replace("\ufffd", "")

    text = HTML_RE.sub(" ", text)
    text = URL_RE.sub(" ", text)
    text = EMAIL_RE.sub(" ", text)

    # Normalize horizontal whitespace
    text = re.sub(r"[^\S\n]+", " ", text)

    # Remove unnecessary spaces around lines
    text = re.sub(r" *\n *", "\n", text)

    # Preserve paragraph boundaries
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def latin_ratio(text):

    letters = LETTER_RE.findall(text)

    if not letters:
        return 0.0

    latin = sum(
        char.isascii()
        or "LATIN" in unicodedata.name(char, "")
        for char in letters
    )

    return latin / len(letters)


def text_hash(text):

    normalized = " ".join(text.split())

    return hashlib.sha256(
        normalized.encode("utf-8")
    ).hexdigest()


# Shared across all splits
seen_hashes = {}

results = {}


# ==============================
# Process one dataset split
# ==============================

def process_split(split):

    input_path = INPUT_DIR / f"{split}.jsonl"
    output_path = OUTPUT_DIR / f"{split}.jsonl"
    temp_path = OUTPUT_DIR / f"{split}.tmp"

    stats = Counter()
    batch = []

    with input_path.open(
        "r", encoding="utf-8"
    ) as source, temp_path.open(
        "w", encoding="utf-8", newline="\n"
    ) as destination:

        def write_batch():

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

                # Include one EOS token
                item["tokens"] = len(ids) + 1

                destination.write(
                    json.dumps(
                        item, ensure_ascii=False
                    ) + "\n"
                )

                stats["kept_documents"] += 1
                stats["cleaned_tokens"] += item["tokens"]
                stats["cleaned_words"] += item["words"]

                stats["cleaned_bytes"] += len(
                    item["text"].encode("utf-8")
                )

            batch.clear()

        for line in tqdm(
            source,
            desc=f"Cleaning {split}",
            unit="docs"
        ):

            if not line.strip():
                continue

            record = json.loads(line)
            original = record["text"]

            stats["raw_documents"] += 1
            stats["raw_tokens"] += record["tokens"]

            stats["raw_bytes"] += len(
                original.encode("utf-8")
            )

            if record.get("split") != split:
                raise ValueError(
                    f"Incorrect split metadata: {split}"
                )

            text = clean_text(original)

            if text != original:
                stats["modified_documents"] += 1

            if len(text) < MIN_CHARS:
                stats["removed_short"] += 1
                continue

            if len(text.split()) < MIN_WORDS:
                stats["removed_short"] += 1
                continue

            if record.get("language") != "en":
                stats["removed_language"] += 1
                continue

            if latin_ratio(text) < MIN_LATIN_RATIO:
                stats["removed_language"] += 1
                continue

            if SPECIAL_RE.search(text):
                stats["removed_special_tokens"] += 1
                continue

            new_hash = text_hash(text)

            if new_hash in seen_hashes:

                previous_split = seen_hashes[new_hash]

                if previous_split == split:
                    stats["removed_within_split_duplicates"] += 1
                else:
                    stats["removed_cross_split_duplicates"] += 1

                continue

            seen_hashes[new_hash] = split

            record["raw_sha256"] = record.get("sha256")
            record["sha256"] = new_hash
            record["text"] = text
            record["words"] = len(text.split())

            batch.append(record)

            if len(batch) >= BATCH_SIZE:
                write_batch()

        write_batch()

    # Replace final output only after successful processing
    temp_path.replace(output_path)

    result = dict(stats)

    for key in [
        "raw_documents",
        "kept_documents",
        "modified_documents",
        "removed_short",
        "removed_language",
        "removed_special_tokens",
        "removed_within_split_duplicates",
        "removed_cross_split_duplicates",
        "raw_tokens",
        "cleaned_tokens",
        "raw_bytes",
        "cleaned_bytes",
        "cleaned_words"
    ]:
        result.setdefault(key, 0)

    required_tokens = urdu_stats[
        "english_replay_targets"
    ][split]["25_percent_english"]

    result["removed_documents"] = (
        stats["raw_documents"]
        - stats["kept_documents"]
    )

    result["raw_mb"] = round(
        stats["raw_bytes"] / 1_000_000, 2
    )

    result["cleaned_mb"] = round(
        stats["cleaned_bytes"] / 1_000_000, 2
    )

    result["tokens_per_word"] = round(
        stats["cleaned_tokens"]
        / max(stats["cleaned_words"], 1),
        3
    )

    result["token_reduction_percent"] = round(
        100 * (
            1 - stats["cleaned_tokens"]
            / max(stats["raw_tokens"], 1)
        ),
        4
    )

    result["required_english_tokens"] = required_tokens

    result["surplus_tokens"] = (
        stats["cleaned_tokens"] - required_tokens
    )

    result["target_satisfied"] = (
        stats["cleaned_tokens"] >= required_tokens
    )

    return result


# ==============================
# Execute cleaning
# ==============================

# Prioritize held-out data when resolving
# duplicates between different splits.
for split in ["val", "test", "train"]:

    print(f"\nProcessing {split.upper()}...")

    results[split] = process_split(split)


# ==============================
# Generate overall statistics
# ==============================

total = {}

for key in [
    "raw_documents",
    "kept_documents",
    "removed_documents",
    "modified_documents",
    "removed_short",
    "removed_language",
    "removed_special_tokens",
    "removed_within_split_duplicates",
    "removed_cross_split_duplicates",
    "raw_tokens",
    "cleaned_tokens",
    "cleaned_words",
    "raw_bytes",
    "cleaned_bytes",
    "required_english_tokens",
    "surplus_tokens"
]:

    total[key] = sum(
        results[s][key] for s in SPLITS
    )

total["raw_mb"] = round(
    total["raw_bytes"] / 1_000_000, 2
)

total["cleaned_mb"] = round(
    total["cleaned_bytes"] / 1_000_000, 2
)

total["tokens_per_word"] = round(
    total["cleaned_tokens"]
    / max(total["cleaned_words"], 1),
    3
)

total["all_targets_satisfied"] = all(
    results[s]["target_satisfied"]
    for s in SPLITS
)

results["total"] = total

with STATS_FILE.open(
    "w", encoding="utf-8"
) as f:
    json.dump(results, f, indent=4)

print("\n" + "=" * 60)
print("ENGLISH CLEANING RESULTS")
print("=" * 60)

print(json.dumps(results, indent=4))

print("\nStatistics saved:", STATS_FILE)
print("Cleaned data saved:", OUTPUT_DIR)

if total["all_targets_satisfied"]:
    print("\nSUCCESS: All English token targets satisfied.")
else:
    print("\nWARNING: Additional English data may be needed.")
