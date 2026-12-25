# Urdu–English Qwen2.5-0.5B · Stage 1

The six files in [the release manifest](reports/stage1/manifest.json) are the training and evaluation inputs. Only read the three named splits per dataset. Earlier reports under reports/cpt and reports/sft describe intermediate data.

Run from the repository with Python 3.13.7. The default local data directory is a sibling of this repository. Override DATA for other layouts.

```sh
DATA="${DATA:-../data}"
python3 data_collection/verify_stage1.py "$DATA" --plans "$DATA/ratio_plans"
```

## Rebuild a separate copy

Use the original private archive or the preserved input snapshot. Avoid extracting the archive over a published release. The build requires only tokenizers and the public Qwen tokenizer JSON, no model weights. The script checks its SHA-256. For historical collection tools use requirements.txt.

```sh
python3 -m pip install tokenizers==0.21.4
curl -fLsS https://huggingface.co/Qwen/Qwen2.5-0.5B/resolve/main/tokenizer.json -o "$DATA/tokenizer.json"
python3 data_collection/stage1.py "$DATA/stage1_original" "$DATA/rebuilt" "$DATA/tokenizer.json"
python3 data_collection/check_tokens.py "$DATA/rebuilt" "$DATA/tokenizer.json" "$DATA/recount.json"
python3 data_collection/sft/reverse_overlap.py "$DATA/rebuilt"
python3 data_collection/ratio_plan.py "$DATA/rebuilt/mixed_cpt/train.jsonl" "$DATA/rebuilt/ratio_plans"
python3 data_collection/verify_stage1.py "$DATA/rebuilt" --archive ../data.zip --plans "$DATA/rebuilt/ratio_plans"
```

The output directory must be new. To rebuild from an extracted original archive replace the first argument to stage1.py with its data directory. A clean reverse check prints an empty list. The optional archive check also verifies all six original files. Keep licensed content, the human review worksheet, and backups private.

See [Stage 1](docs/STAGE1.md) for sourcing, quality limits and the review replay.
