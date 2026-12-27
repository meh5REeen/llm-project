"""Offline checks. Synthetic model outputs only exist in temporary storage."""
from evaluate import *
from benchmark import build
from tempfile import TemporaryDirectory
from collections import Counter
import torch
from transformers import Qwen2Config,Qwen2ForCausalLM,PreTrainedTokenizerFast
torch.set_num_threads(2)
base=Path(__file__).resolve().parents[2]
with TemporaryDirectory() as d:
    root=Path(d)
    for name in ['Stage4_Eval','Stage4_CPT']:
        with zipfile.ZipFile(base/(name+'.zip')) as z:
            z.extractall(root)
    assert adapters(root,'cpt')[0][1]==CPT_HASH
    qs=prompts(root)
    assert list(qs.values())==build() and len(qs)==100
    assert Counter(q['lang'] for q in qs.values())=={'ur':50,'en':50}
    def norm(s):return ' '.join(re.findall(r'\w+',s.casefold()))
    keys={norm(q['prompt']) for q in qs.values()}
    assert len(keys)==100
    for s in ('train','val'):
        for r in lines(base/'data/sft/final'/f'{s}.jsonl'):
            assert norm(r['messages'][0]['content']) not in keys
    print('100 unique prompts, no normalized SFT train/validation prompt matches',flush=True)
    tok=PreTrainedTokenizerFast(tokenizer_file=sys.argv[1],eos_token='<|endoftext|>',pad_token='<|endoftext|>')
    tok.chat_template="{% for m in messages %}{{ m['content'] }}{% endfor %}"
    data=corpus(root/'stage4_test.jsonl',tok)
    assert [len(data[l]) for l in ('ur','en')]==[4460097,1495347]
    print('Verified 5,955,444 test tokens',flush=True)
    model=Qwen2ForCausalLM(Qwen2Config(vocab_size=152064,hidden_size=8,intermediate_size=16,num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=1)).eval()
    q=next(iter(qs.values()))
    assert generate(model,tok,q)['generated_tokens']>0
    assert perplexity(model,data['en'][:520])['targets']==519
    assert all(1<=v<=5 for v in grade(model,tok,q,'test').values())
    for mode in MODELS+['cpt']:
        save(root/(mode+'_eval.json'),dict(config=dict(model=mode,prompts=PROMPT_HASH,test=TEST_HASH),
            responses=[dict(id=k,answer='test',hit_limit=False) for k in qs],scores={l:dict(ppl=5.) for l in ['ur','en']}))
    rows=combined(root,qs)
    for r in rows:
        r['scores']=dict.fromkeys(DIMS,4 if r['model']=='cpt_sft' else 3)
    save(root/'judgments.json',dict(rows=rows))
    out=root/'summary'
    out.mkdir()
    archive(out,analyze(root,out))
    assert read(out/'cpt_sft_minus_direct.json')['wins']==100
    assert len(list(csv.DictReader((out/'failure_candidates.csv').open())))==24
    print('PASS: tiny Qwen inference, judge scoring and synthetic analysis')
