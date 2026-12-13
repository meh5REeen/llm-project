
from datasets import load_dataset
from transformers import AutoTokenizer

DATASET_NAME = "HuggingFaceFW/fineweb-edu"
DATASET_CONFIG = "sample-10BT"
REVISION = "v1.4.0"
MODEL_NAME = "Qwen/Qwen2.5-0.5B"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

dataset = load_dataset(
    DATASET_NAME,
    name=DATASET_CONFIG,
    revision=REVISION,
    split="train",
    streaming=True
)

total_tokens = 0
total_words = 0
total_docs = 0

print("Dataset loaded successfully!")
print("Dataset:", DATASET_NAME)
print("Configuration:", DATASET_CONFIG)

for i, example in enumerate(dataset.take(10), 1):

    text = example["text"]

    tokens = tokenizer.encode(
        text,
        add_special_tokens=False,
        verbose=False
    )

    word_count = len(text.split())
    token_count = len(tokens) + 1

    total_docs += 1
    total_words += word_count
    total_tokens += token_count

    print("\n" + "=" * 60)
    print("Document:", i)
    print("Language:", example.get("language"))
    print("Language score:", example.get("language_score"))
    print("Educational score:", example.get("score"))
    print("URL:", example.get("url"))
    print("Words:", word_count)
    print("Qwen tokens:", token_count)
    print("\nText sample:")
    print(text[:500])

print("\n" + "=" * 60)
print("SAMPLE STATISTICS")
print("Documents:", total_docs)
print("Total words:", total_words)
print("Total Qwen tokens:", total_tokens)

if total_docs:
    print("Average tokens per document:",
          round(total_tokens / total_docs, 2))

if total_words:
    print("Tokens per word:",
          round(total_tokens / total_words, 3))
