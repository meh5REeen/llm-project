
import json
from pathlib import Path
from transformers import AutoTokenizer
from tqdm import tqdm

# Change this to your existing corpus directory
DATA_DIR = Path("data/urdu")

MODEL_NAME = "Qwen/Qwen2.5-0.5B"
DELIMITER = "<|endoftext|>"
BATCH_SIZE = 64

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


def read_documents(path):
    buffer = ""

    with open(path, "r", encoding="utf-8") as f:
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


def analyze_file(path):
    total_tokens = 0
    total_words = 0
    total_docs = 0
    batch = []

    def count_batch(documents):
        encoded = tokenizer(
            documents,
            add_special_tokens=False,
            truncation=False,
            return_attention_mask=False,
            verbose=False
        )

        # Include one EOS token per document
        return sum(
            len(ids) + 1
            for ids in encoded["input_ids"]
        )

    for document in tqdm(
        read_documents(path),
        desc=path.name,
        unit="docs"
    ):
        total_docs += 1
        total_words += len(document.split())
        batch.append(document)

        if len(batch) >= BATCH_SIZE:
            total_tokens += count_batch(batch)
            batch.clear()

    if batch:
        total_tokens += count_batch(batch)

    return {
        "documents": total_docs,
        "size_mb": round(
            path.stat().st_size / 1_000_000, 2
        ),
        "words": total_words,
        "tokens": total_tokens,
        "tokens_per_word": round(
            total_tokens / max(total_words, 1), 3
        )
    }


results = {}

for split in ["train", "val", "test"]:
    path = DATA_DIR / f"{split}.txt"

    if not path.exists():
        raise FileNotFoundError(path)

    results[split] = analyze_file(path)


results["total"] = {
    key: sum(
        results[split][key]
        for split in ["train", "val", "test"]
    )
    for key in ["documents", "size_mb", "words", "tokens"]
}


results["english_replay_targets"] = {}

for split in ["train", "val", "test"]:
    urdu_tokens = results[split]["tokens"]

    results["english_replay_targets"][split] = {
        "20_percent_english": round(urdu_tokens / 4),
        "25_percent_english": round(urdu_tokens / 3),
        "30_percent_english": round(urdu_tokens * 3 / 7)
    }


with open(
    "reports/cpt/urdu_token_stats.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(results, f, indent=4)


print(json.dumps(results, indent=4))
print("\nSaved: reports/cpt/urdu_token_stats.json")
