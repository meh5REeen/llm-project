"""Offline CPU tests with a tiny random Qwen2 and a byte-level tokenizer. Run: python stage3/test_sft.py"""
import json, sys, tempfile
from pathlib import Path
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

sys.path.insert(0, str(Path(__file__).parent))
import sft


def tiny_tokenizer():
    vocab = {c: i for i, c in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    t = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    t.decoder = decoders.ByteLevel()
    t.add_special_tokens(["<|endoftext|>", sft.IM_START, sft.IM_END])
    return PreTrainedTokenizerFast(tokenizer_object=t, eos_token="<|endoftext|>",
                                   additional_special_tokens=[sft.IM_START, sft.IM_END])


def tiny_model(tok):
    torch.manual_seed(0)
    return Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64,
                                        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2))


def row(i, lang, prompt, reply):
    return dict(uid=f"{lang}{i:03}", candidate_language=lang,
                messages=[dict(role="user", content=prompt), dict(role="assistant", content=reply)])


def main():
    tok = tiny_tokenizer()
    tok.chat_template = sft.CHAT_TEMPLATE
    r = row(0, "ur", "سلام", "وعلیکم السلام")
    e, _ = sft.encode_example(r, tok, 512)
    supervised = [x for x in e["labels"] if x != -100]
    assert tok.decode(supervised) == "وعلیکم السلام" + sft.IM_END, "only the reply and <|im_end|> are supervised"
    assert e["input_ids"] == tok(tok.apply_chat_template(r["messages"], tokenize=False),
                                 add_special_tokens=False)["input_ids"], "matches the saved chat template"
    assert sft.encode_example(r, tok, 10) == (None, "too_long")
    assert sft.encode_example(row(1, "en", sft.IM_END, "x"), tok, 512)[1] == "special_token_in_text"

    # Padding must not change the loss
    model = sft.get_peft_model(tiny_model(tok), sft.LoraConfig(r=2, target_modules=sft.TARGETS))
    model.eval()
    other, _ = sft.encode_example(row(2, "en", "a much longer prompt here", "and a longer reply too"), tok, 512)
    with torch.no_grad():
        together = float(sft.loss_sum(model, [e, other], 0)[0])
        apart = float(sft.loss_sum(model, [e], 0)[0]) + float(sft.loss_sum(model, [other], 0)[0])
    assert abs(together - apart) < 1e-2, (together, apart)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for split, n in (("train", 16), ("val", 4)):
            rows = [row(i, "ur" if i % 2 else "en", f"q {i % 3}", "جواب" if i % 2 else "answer") for i in range(n)]
            (tmp / f"{split}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows),
                                               encoding="utf-8")
        cfg = dict(verify_hashes=False, epochs=2, examples_per_step=4, eval_every=3, lr=5e-3,
                   lora_dropout=0.0, max_batch_tokens=128)
        kw = dict(config=cfg, tokenizer=tok)
        full = sft.run(tmp, tmp / "full", model=tiny_model(tok), **kw)
        sft.run(tmp, tmp / "part", model=tiny_model(tok), stop_after=4, **kw)
        resumed = sft.run(tmp, tmp / "part", model=tiny_model(tok), resume=tmp / "part/resume.pt", **kw)
        assert full["finished"] and resumed["finished"] and full["step"] == 8
        assert full["best"]["val_loss"] < full["history"][0]["val_loss"], "loss should fall"
        assert abs(full["best"]["val_loss"] - resumed["best"]["val_loss"]) < 1e-4, "resume matches"
        for name in ("adapter/adapter_model.safetensors", "adapter_final", "metrics.json", "history.csv",
                     "loss.png", "perplexity.png", "samples.json", "data_report.json", "run_config.json"):
            assert (tmp / "full" / name).exists(), name
        # CPT route: a Stage 2 style adapter must be merged into the base before SFT
        cpt = sft.get_peft_model(tiny_model(tok), sft.LoraConfig(r=2, target_modules=sft.TARGETS))
        cpt.peft_config["default"].base_model_name_or_path = sft.BASE
        with torch.no_grad():
            for name, p in cpt.named_parameters():
                if "lora_B" in name:
                    p.fill_(0.05)
        cpt.eval()
        cpt.save_pretrained(tmp / "cpt", save_embedding_layers=False)
        ids = torch.tensor([[5, 6, 7]])
        with torch.no_grad():
            expected = cpt(ids).logits
        original = sft.AutoModelForCausalLM.from_pretrained
        sft.AutoModelForCausalLM.from_pretrained = lambda *a, **k: tiny_model(tok)
        try:
            merged = sft.load_start_model(dict(cpt_adapter=str(tmp / "cpt")), "cpu").eval()
            with torch.no_grad():
                assert torch.allclose(merged(ids).logits, expected, atol=1e-5), "CPT weights merged"
                assert not torch.allclose(tiny_model(tok).eval()(ids).logits, expected, atol=1e-3)
        finally:
            sft.AutoModelForCausalLM.from_pretrained = original
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
