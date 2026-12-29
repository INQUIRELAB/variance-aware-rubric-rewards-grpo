"""Do training questions (RaR heart rows) overlap with the 174 test questions? Exact and near duplicates. usage: train_test_overlap.py dataset.jsonl (needs items.json of rebuild_prompts.py)"""
import json,re,unicodedata,numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
nrm=lambda s:re.sub(r"\W+"," ",unicodedata.normalize("NFKC",s).lower()).strip()
q=lambda r:next((m["content"] for m in r["prompt"] if m.get("role")=="user"),"") if isinstance(r["prompt"],list) else str(r["prompt"])
import sys; f=sys.argv[1]
tr=list(dict.fromkeys(q(r) for r in map(json.loads,open(f,encoding="utf-8")) if r["split"]=="train" and r["heart_related"]=="YES"))
te=list(dict.fromkeys(i["prompt"] for i in json.load(open("items.json",encoding="utf-8"))))
A,B={nrm(x) for x in tr},{nrm(x) for x in te}; print("unique train",len(tr),"unique test",len(te),"exact overlap after normalising",len(A&B))
v=TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True,stop_words="english").fit(tr+te); S=(v.transform(te)@v.transform(tr).T).toarray(); m=S.max(1)
print("closest training question per test question, word TF-IDF cosine: median %.2f, 95th %.2f, max %.2f; >=0.5: %d, >=0.8: %d"%(np.median(m),np.percentile(m,95),m.max(),(m>=.5).sum(),(m>=.8).sum()))
g=lambda s:set(zip(*[nrm(s).split()[i:] for i in range(8)])); G=set().union(*map(g,tr)); print("test questions sharing any 8-word run with training",sum(bool(g(t)&G) for t in te))
for i in np.argsort(-m)[:4]: print("%.2f"%m[i],"| TEST:",te[i][:200].replace("\n"," "),"| TRAIN:",tr[S[i].argmax()][:200].replace("\n"," "))
