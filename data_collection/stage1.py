"""Build an immutable, reproducible Stage 1 release from original JSONL splits."""
from collections import Counter, defaultdict
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import unicodedata as ud
from sft.check_cpt_overlap import scan
from sft.reverse_overlap import check as reverse_check

SPLITS = ("train","val","test")
FOLDERS = {"cpt":"mixed_cpt","sft":"sft/final"}
TOKENIZER = "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"
HTML = re.compile(r"</?(?:div|span|br|p|img|a|script|body|strong|li|iframe|table)\b[^>]*>", re.I)
REJECT = {
    "a090becc02d7df213e515beb33f1255062b555285d555da8db6252cd8691be9b":"unclear Urdu wording",
    "3126904db2223fe2d8f5eafafa150f7417a362a8d6ac4abc9427c53bd79ee8b1":"ambiguous work-rate problem",
    "8011de6dcf2c5c050e297c56af61e32721f98ca0cd51f18bd411598692227f53":"answer in CPT train",
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    with path.open("rb") as f:
        import hashlib
        return hashlib.file_digest(f,"sha256").hexdigest()


def key(text):
    return sha256(" ".join(text.lower().split()).encode()).digest()


def dump(path, obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,sort_keys=True,indent=2)+"\n")


def build(src, dest, tokenizer):
    from tokenizers import Tokenizer
    require(digest(tokenizer)==TOKENIZER, "Unexpected tokenizer")
    tok = Tokenizer.from_file(str(tokenizer))
    dest.mkdir(parents=True,exist_ok=False)
    report = scan(src)
    flagged = {tuple(x[:3]) for x in report["flagged"]}
    changes = []
    inputs = {}
    for kind, folder in FOLDERS.items():
        (dest / folder).mkdir(parents=True)
        seen = set()
        for split in SPLITS:
            name = folder+"/"+split+".jsonl"
            inputs[name] = digest(src/name)
            with (src/name).open("rb") as f, (dest/name).open("wb") as out:
                for i,line in enumerate(f,1):
                    r = json.loads(line)
                    reason = "passage overlap" if (kind,split,i) in flagged else None
                    if kind=="cpt":
                        t = ud.normalize("NFC",r["text"])
                        if "<" in t and HTML.search(t):
                            reason = "HTML-like markup"
                        if t!=r["text"]:
                            r["text"] = t
                            r["tokens"] = len(tok.encode(t,add_special_tokens=False).ids)+1
                            changes.append([kind,split,i,"NFC and recount"])
                        k = key(t)
                    else:
                        p,a = [m["content"] for m in r["messages"]]
                        if "�" in p+a:
                            reason = "corrupted Unicode"
                        reason = REJECT.get(r["uid"],reason)
                        k = key(ud.normalize("NFKC",p).casefold())
                    if k in seen:
                        reason = "duplicate" if kind=="cpt" else "duplicate prompt"
                    if reason:
                        changes.append([kind,split,i,reason])
                        continue
                    seen.add(k)
                    out.write((json.dumps(r,ensure_ascii=False)+"\n").encode())
            print("Built",name,flush=True)
    dump(dest/"changes.json",changes)
    dump(dest/"input_sha256.json",inputs)
    dump(dest/"before_overlap.json",report)


def validate(root):
    stats = {}
    review = defaultdict(list)
    groups = {}
    uids = set()
    for kind,folder in FOLDERS.items():
        seen = set()
        for split in SPLITS:
            name = folder+"/"+split+".jsonl"
            counts, tokens, sources, tasks, answers = [Counter() for _ in range(5)]
            with (root/name).open("rb") as f:
                for i,line in enumerate(f,1):
                    r = json.loads(line)
                    if kind=="cpt":
                        t,l,n = r["text"],r["language"],r["tokens"]
                        require(r["split"]==split and t.strip() and ud.is_normalized("NFC",t), (name,i))
                        require("<" not in t or not HTML.search(t),(name,i))
                        k = key(t)
                    else:
                        l,n = r["candidate_language"],r["content_tokens"]
                        require([m["role"] for m in r["messages"]]==["user","assistant"],(name,i))
                        p,a = [m["content"] for m in r["messages"]]
                        t = p+a
                        require(p.strip() and a.strip() and r["sft_split"]==split,(name,i))
                        require(n==r["response_tokens"]+r["prompt_tokens"],(name,i))
                        require(r["uid"] not in uids and r["uid"] not in REJECT,(name,i))
                        uids.add(r["uid"])
                        for g in (("group",r["group_id"]),("source",r["source"],r["source_id"])):
                            require(groups.setdefault(g,split)==split,(name,i))
                        k = key(ud.normalize("NFKC",p).casefold())
                        sources[r["source"]]+=1
                        answers[l]+=r["response_tokens"]
                        cat = r["category"]
                        tasks[l+"/"+cat]+=1
                        if split=="train":
                            bucket = cat if cat in ("qa","translation","summarization","reasoning") else "other"
                            review[bucket,l].append((r["uid"],cat,l,p,a))
                    require(l in ("ur","en") and n>0 and "�" not in t and "\x00" not in t,(name,i))
                    require(k not in seen,(name,i,"duplicate"))
                    seen.add(k)
                    counts[l]+=1
                    tokens[l]+=n
            stat = dict(sha256=digest(root/name),records=sum(counts.values()),languages=counts,tokens=tokens)
            if kind=="cpt":
                ratio = tokens["en"]/sum(tokens.values())
                require(.20<=ratio<=.30, (name,ratio))
                stat["english_percent"]=round(100*ratio,5)
            else:
                stat.update(sources=sources, response_tokens=answers, tasks=tasks)
            stats[name]=stat
            print("Verified",name,flush=True)
    with (root/"human_review.csv").open("w",newline="",encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["uid","task","language","prompt","response","decision","notes"])
        for bucket,items in sorted(review.items()):
            require(len(items)>=50,bucket)
            for row in sorted(items)[:50]:
                writer.writerow([("'"+x if x.lstrip().startswith(("=","+","-","@")) else x) for x in row]+["",""])
    return stats


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("tokenizer",type=Path)
    a = parser.parse_args()
    build(a.source,a.output,a.tokenizer)
    stats = validate(a.output)
    after = scan(a.output)
    dump(a.output/"after_overlap.json",after)
    require(not after["flagged"],"Remaining contamination")
    reverse = reverse_check(a.output)
    dump(a.output/"reverse_overlap.json",reverse)
    require(not reverse,"Reverse contamination")
    dump(a.output/"manifest.json",stats)
