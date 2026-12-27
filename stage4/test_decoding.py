from pathlib import Path
import json,sys,tempfile,zipfile
import decoding as d
import torch
from transformers import PreTrainedTokenizerFast, Qwen2Config,Qwen2ForCausalLM
torch.set_num_threads(2)
here=Path(__file__).resolve().parent
with tempfile.TemporaryDirectory() as t:
    with zipfile.ZipFile(here.parents[1]/'Stage4_Decoding.zip') as z:
        z.extractall(t)
    assert len(d.paths(Path(t)))==3
assert not {q[2] for q in d.DEV} & {json.loads(l)['prompt'] for l in (here/'prompts.jsonl').read_text().splitlines()}
assert d.boundary('یہ جواب ہے۔') and d.boundary('Yes.') and not d.boundary('No')
tok=PreTrainedTokenizerFast(tokenizer_file=sys.argv[1],eos_token='<|endoftext|>',pad_token='<|endoftext|>',padding_side='left')
ends=[tok.convert_tokens_to_ids('<|im_end|>'),tok.eos_token_id]
assert ends==[151645,151643]
m=Qwen2ForCausalLM(Qwen2Config(vocab_size=152064,hidden_size=8,intermediate_size=16,num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=1)).eval()
assert len(d.probe(m,tok,'cpu',ends))==18
for p in ['greedy','penalty','guarded']:
    rows=d.trial(m,tok,'cpu',ends,p,limit=6)
    counts=d.summary(rows)
    assert counts['natural']+counts['boundary']+counts['capped']==18
print('PASS')
