"""Development-only stopping diagnostics. Keep the primary benchmark frozen."""
from pathlib import Path
import gc, hashlib, json, re, sys, shutil, time
from statistics import median
import torch
from transformers import (AutoTokenizer, AutoModelForCausalLM, StoppingCriteria,
                          LogitsProcessor, NoRepeatNGramLogitsProcessor, RepetitionPenaltyLogitsProcessor)
from peft import PeftModel

BASE='Qwen/Qwen2.5-0.5B'
REV='060db6499f32faf8b98477b0a26969ef7d8b9987'
HASHES={'cpt':'fb69f63768efd61857bbd64d5c90e3e9bc4cd4e0bda130e9634ff5859c0f6c97',
        'direct':'dd4b0ce08a9e64b327053c3b9cb492f19cef2a12558a7698aa8938fa57237fbb',
        'cpt_sft':'ad604d7568a5d6d5802be258270fe7f23639c7aea3d55d1c1ccb0246702b05c3'}
# All requests ask for one sentence, so a sentence boundary is a meaningful fallback.
DEV=[
 ('qa','en','Which organ pumps blood through the body? Answer in one sentence.','The heart pumps blood through the body.'),
 ('qa','ur','جسم میں خون کون سا عضو پمپ کرتا ہے؟ ایک جملے میں جواب دیں۔','دل جسم میں خون پمپ کرتا ہے۔'),
 ('qa','en','How many days are in a leap year? Answer in one sentence.','A leap year has 366 days.'),
 ('qa','ur','لیپ کے سال میں کتنے دن ہوتے ہیں؟ ایک جملے میں جواب دیں۔','لیپ کے سال میں 366 دن ہوتے ہیں۔'),
 ('qa','en','What is the capital of Nepal? Use one sentence.','Kathmandu is the capital of Nepal.'),
 ('qa','ur','نیپال کا دارالحکومت کیا ہے؟ ایک جملے میں بتائیں۔','نیپال کا دارالحکومت کھٹمنڈو ہے۔'),
 ('translation','ur','Translate into one Urdu sentence: My brother bought a green bicycle yesterday.','میرے بھائی نے کل ایک سبز سائیکل خریدی۔'),
 ('translation','en','ایک انگریزی جملے میں ترجمہ کریں۔ ہم جمعرات کو باغ جائیں گے۔','We will visit the garden on Thursday.'),
 ('translation','ur','Translate into one Urdu sentence: The orange cat is sleeping under the chair.','نارنجی بلی کرسی کے نیچے سو رہی ہے۔'),
 ('translation','en','ایک انگریزی جملے میں ترجمہ کریں۔ باورچی نے سوپ میں نمک نہیں ڈالا۔','The cook did not add salt to the soup.'),
 ('summary','en','Summarize in one sentence: The roof leaked during a storm. The theatre will close for two days to fix the leak.','The theatre will close for two days to repair a roof leak.'),
 ('summary','ur','ایک جملے میں خلاصہ کریں۔ طوفان میں چھت ٹپکنے لگی۔ مرمت کے لیے تھیٹر دو دن بند رہے گا۔','چھت کی مرمت کے لیے تھیٹر دو دن بند رہے گا۔'),
 ('summary','en','Summarize in one sentence: The market had too few stalls. Ten new stalls were added in April to reduce waiting times.','The market added ten stalls in April to shorten waits.'),
 ('summary','ur','ایک جملے میں خلاصہ کریں۔ بازار میں دکانیں کم تھیں۔ انتظار کم کرنے کے لیے اپریل میں دس نئی دکانیں کھولی گئیں۔','انتظار کم کرنے کے لیے اپریل میں دس نئی دکانیں کھولی گئیں۔'),
 ('translation','en','ایک انگریزی جملے میں ترجمہ کریں۔ کھڑکی کے پاس دو کرسیاں ہیں۔','There are two chairs near the window.'),
 ('translation','ur','Translate into one Urdu sentence: The painter finished the wall before sunset.','مصور نے سورج ڈوبنے سے پہلے دیوار پر کام مکمل کر لیا۔'),
 ('summary','ur','ایک جملے میں خلاصہ کریں۔ ریل کا پل تیار ہو گیا۔ پیر سے دونوں شہروں کے درمیان ٹرین چلے گی۔','پل بننے کے بعد پیر سے دونوں شہروں میں ریل سروس شروع ہو گی۔'),
 ('summary','en','Summarize in one sentence: The railway bridge is finished. Trains between the two cities begin on Monday.','Trains start on Monday after completion of the railway bridge.')]

def chat(p):
    return f'<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n'

def paths(root):
    found={}
    for path in root.rglob('adapter_model.safetensors'):
        h=hashlib.sha256(path.read_bytes()).hexdigest()
        for key,expected in HASHES.items():
            if h==expected:
                if not (path.parent/'adapter_config.json').is_file():
                    raise ValueError('Missing adapter config')
                found[key]=path.parent
    if set(found)!=set(HASHES):
        raise ValueError(f'Attach Stage4_Decoding only. Found {list(found)}')
    return found

class AnswerOnly(LogitsProcessor):
    def __init__(self,start):
        self.start=start
        self.penalty=RepetitionPenaltyLogitsProcessor(1.12)
        self.block=NoRepeatNGramLogitsProcessor(4)

    def __call__(self,input_ids,scores):
        response=input_ids[:,self.start:]
        if response.shape[1]==0:
            return scores
        return self.block(response,self.penalty(response,scores))

def boundary(text):
    return bool(re.search(r'[a-zA-Z0-9ء-ۓ]',text) and re.search(r'[.!?۔؟](?:["”’)]*)\s*$|\n\s*\n$',text))

class SentenceStop(StoppingCriteria):
    def __init__(self,tok,start):
        self.tok,self.start=tok,start
        self.at=None

    def __call__(self,input_ids,scores,**kwargs):
        ids=input_ids[:,self.start:]
        flags=torch.tensor([boundary(s) for s in self.tok.batch_decode(ids,skip_special_tokens=True)],device=ids.device)
        if self.at is None:
            self.at=torch.zeros_like(flags,dtype=torch.long)
        self.at[(self.at==0)&flags]=ids.shape[1]
        return flags

@torch.inference_mode()
def probe(model,tok,device,ends):
    result=[]
    for task,lang,p,ref in DEV:
        ids=tok.encode(chat(p),add_special_tokens=False)+tok.encode(ref,add_special_tokens=False)
        x=torch.tensor([ids],device=device)
        scores=model(input_ids=x,use_cache=False,num_logits_to_keep=1).logits[0,-1].float()
        if not torch.isfinite(scores).all():
            raise ValueError('Invalid logits')
        top=int(scores.argmax())
        result.append(dict(prompt=p,reference=ref,top_id=top,top_token=tok.decode([top]),
            end_rank=int((scores>scores[ends[0]]).sum())+1,eot_rank=int((scores>scores[ends[1]]).sum())+1,
            end_gap=float(scores.max()-scores[ends[0]])))
    return result

@torch.inference_mode()
def trial(model,tok,device,ends,policy,limit=128):
    rows=[]
    for i in range(0,len(DEV),6):
        batch=DEV[i:i+6]
        x=tok([chat(q[2]) for q in batch],padding=True,return_tensors='pt',
              return_token_type_ids=False,add_special_tokens=False).to(device)
        start=x.input_ids.shape[1]
        stop=SentenceStop(tok,start)
        opts={}
        if policy!='greedy':
            opts['logits_processor']=[AnswerOnly(start)]
        if policy=='guarded':
            opts['stopping_criteria']=[stop]
        y=model.generate(**x,do_sample=False,num_beams=1,use_cache=True,max_new_tokens=limit,
            pad_token_id=tok.pad_token_id,eos_token_id=ends,**opts)
        for j,(task,lang,p,ref) in enumerate(batch):
            ids=y[j,start:].tolist()
            at=int(stop.at[j]) if stop.at is not None else 0
            if at:
                ids=ids[:at]
            pos=next((n for n,t in enumerate(ids) if t in ends),None)
            if pos is not None:
                ids=ids[:pos+1]
                reason='im_end' if ids[-1]==ends[0] else 'endoftext'
            elif at:
                reason='boundary'
            else:
                reason='cap'
            text=tok.decode(ids,skip_special_tokens=True).strip()
            rows.append(dict(prompt=p,task=task,lang=lang,reference=ref,answer=text,stop=reason,
                tokens=len(ids),last_ids=ids[-5:],repeat=bool(re.search(r'(.{12,})\s*\1',text)),
                artifact='FilterWhere' in text,empty=not text))
    return rows

def summary(rows):
    return dict(n=len(rows),natural=sum(r['stop'] in ('im_end','endoftext') for r in rows),
        boundary=sum(r['stop']=='boundary' for r in rows),capped=sum(r['stop']=='cap' for r in rows),
        median_tokens=median(r['tokens'] for r in rows),
        **{key:sum(r[key] for r in rows) for key in ('repeat','artifact','empty')})

def main(root,out):
    start=time.monotonic()
    out.mkdir(parents=True,exist_ok=True)
    folders=paths(root)
    tok=AutoTokenizer.from_pretrained(BASE,revision=REV,padding_side='left')
    ends=[tok.convert_tokens_to_ids('<|im_end|>'),tok.eos_token_id]
    assert ends==[151645,151643] and tok.encode('<|im_end|>',add_special_tokens=False)==[ends[0]]
    print('Verified end IDs',ends,flush=True)
    report=dict(revision=REV,hashes=HASHES,end_ids=ends,results={})
    device='cuda:0'
    for name in ['cpt_sft','direct']:
        print('Loading',name,flush=True)
        model=AutoModelForCausalLM.from_pretrained(BASE,revision=REV,torch_dtype=torch.float32)
        if name=='cpt_sft':
            model=PeftModel.from_pretrained(model,str(folders['cpt'])).merge_and_unload()
        active=PeftModel.from_pretrained(model,str(folders[name])).eval()
        # Match the benchmark merge precision. Compare the live adapter and merged logits before casting.
        with torch.inference_mode():
            ids=torch.tensor([tok.encode(chat(DEV[0][2]),add_special_tokens=False)])
            before=active(input_ids=ids,num_logits_to_keep=1).logits.clone()
        model=active.merge_and_unload().eval()
        del active
        with torch.inference_mode():
            after=model(input_ids=ids,num_logits_to_keep=1).logits
        result=dict(merge_max_logit_delta=float((after-before).abs().max()),
                    merge_top_match=bool(after.argmax()==before.argmax()))
        model=model.half().to(device).eval()
        diagnostic=probe(model,tok,device,ends)
        result.update(probes=diagnostic,median_end_rank=median(r['end_rank'] for r in diagnostic),
                      top_stop_count=sum(r['top_id'] in ends for r in diagnostic))
        print(name,'reference-end probes', {k:v for k,v in result.items() if k!='probes'},flush=True)
        report['results'][name]=result
        for policy in ('greedy','penalty','guarded'):
            rows=trial(model,tok,device,ends,policy)
            result[policy]=dict(summary=summary(rows),rows=rows)
            print(name,policy,summary(rows),flush=True)
            report['elapsed_seconds']=time.monotonic()-start
            (out/'diagnostics.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
        del model
        gc.collect()
        torch.cuda.empty_cache()
    print('Download',shutil.make_archive(str(out),'zip',out),flush=True)

if __name__=='__main__':
    main(Path(sys.argv[2]),Path(sys.argv[3]))
