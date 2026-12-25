"""Prove retention and token-count inheritance from the independently recounted snapshot."""
from pathlib import Path
import json
import sys
from collections import Counter
import unicodedata
from tokenizers import Tokenizer
from stage1 import FOLDERS,SPLITS,require,TOKENIZER,digest


def check(original,release,tokenizer):
    require(digest(tokenizer)==TOKENIZER,"Wrong tokenizer")
    tok=Tokenizer.from_file(str(tokenizer))
    events=json.loads((release/"changes.json").read_text())
    result={}
    for kind,folder in FOLDERS.items():
        for split in SPLITS:
            name=folder+"/"+split+".jsonl"
            actions={i:why for k,s,i,why in events if k==kind and s==split}
            stats=Counter()
            with (original/name).open("rb") as src,(release/name).open("rb") as dst:
                for i,before in enumerate(src,1):
                    action=actions.pop(i,None)
                    if action and action!="NFC and recount":
                        stats["removed"]+=1
                        continue
                    after=next(dst)
                    if action:
                        r=json.loads(before)
                        r["text"]=unicodedata.normalize("NFC",r["text"])
                        r["tokens"]=1+len(tok.encode(r["text"],add_special_tokens=False).ids)
                        require(r==json.loads(after),(name,i))
                        stats["recounted"]+=1
                    else:
                        if before.rstrip()!=after.rstrip():
                            require(json.loads(before)==json.loads(after),(name,i))
                        stats["identical"]+=1
                require(not actions and not dst.read(1),name)
            result[name]=stats
    return result


if __name__=="__main__":
    print(json.dumps(check(*map(Path,sys.argv[1:])),indent=2))
