"""Third judge: Muse Glimmer 1.5 (local, port 18330) with judge_response() and the paper's judge prompt unchanged. Only model, output limit (4,096, room for its reasoning) and reasoning effort are set for it. Resumes.
usage: judge_answers_glimmer.py <effort> <parallel> phys | <model name> ...   Answers: 408 prompts, one per prompt (first row of each of the 174 old prompts, the 234 new ones)."""
import sys,os,json,time,threading
from concurrent.futures import ThreadPoolExecutor
from openai import OpenAI
from pydantic import BaseModel
E="./"; O=E+os.environ.get("GOUT","glimmer")+"/"; os.makedirs(O,exist_ok=True); eff,W=sys.argv[1],int(sys.argv[2])
S=open(E+"comprehensive_evaluation.py",encoding="utf-8").read(); i=S.index("class CriterionEvaluation(_PydanticBase)"); j=S.index("# =============================================================================\n# SMOKE TEST",i)
c=OpenAI(base_url="http://127.0.0.1:"+os.environ.get("GPORT","18330")+"/v1",api_key="x",timeout=900,max_retries=4); orig=c.chat.completions.create; N=[0,0]; L=threading.Lock()
def create(**k):
    k.update(model="glimmer",max_completion_tokens=int(os.environ.get("MAXTOK","4096")),reasoning_effort=eff); r=orig(**k)
    with L: N[0]+=1; N[1]+=r.usage.completion_tokens
    return r
c.chat.completions.create=create; g={"_PydanticBase":BaseModel,"time":time,"groq_client":c}; exec(S[i:j],g)
rd=lambda f:[json.loads(l) for l in open(f,encoding="utf-8")]
def run(out,todo,f,key):
    done={x[key] for x in rd(out)} if os.path.exists(out) else set(); todo=[r for r in todo if r[key] not in done]; t=time.time(); n0=N[0]
    with open(out,"a") as h, ThreadPoolExecutor(W) as ex:
        def one(r):
            x=f(r)
            with L: h.write(json.dumps(x)+"\n"); h.flush()
        list(ex.map(one,todo))
    d=time.time()-t; print(os.path.basename(out),"rows",len(rd(out)),"new",len(todo),f"{d:.0f}s",f"{(N[0]-n0)/max(d,1):.2f} calls/s",flush=True)
if sys.argv[3]=="phys":
    run(O+"phys.jsonl",rd(E+"phys_rows.jsonl"),lambda r:{"i":r["i"],"verdict":g["judge_response"](r["completion"],r["question"],[{"criterion":r["rubric"],"points":1}])["criteria_results"][0]["verdict"]},"i"); sys.exit()
I=json.load(open(E+"out/items.json")); X=json.load(open(E+"items_extra.json")); one={}; [one.setdefault(x["prompt_id"],x["sample_idx"]) for x in I]; keep=set(one.values())
F={"base":"published/base_model_responses","hybrid":"published/grpo_hybrid_responses","complexity":"published/grpo_complexity_responses","sft":None,"rar_implicit":"out_impl/rar_implicit","rar_explicit":"out_expl/rar_explicit","hybrid_fresh":"out_hybrid_fresh/hybrid_fresh","complexity_fresh":"out_complexity_fresh/complexity_fresh"}
for m in sys.argv[3:]:
    p=F[m] or next(q for q in ("out/sft_only","out/sft","out_sft/sft_only") if os.path.exists(E+q+".jsonl"))
    for tag,items,rows in (("old",I,[r for r in rd(E+p+".jsonl") if r["sample_idx"] in keep]),("new",X,rd(E+f"extra/{m}.jsonl"))):
        assert len(rows)==(174 if tag=="old" else 234),(m,tag,len(rows))
        def f(r):
            it=items[r["sample_idx"]]; assert it["prompt"][:500]==r["prompt"][:500],r["sample_idx"]
            x=g["judge_response"](r["response"],it["prompt"],it["rubrics"]); return {"sample_idx":r["sample_idx"],"empty":not r["response"].strip(),"errors":sum(q["verdict"]=="error" for q in x["criteria_results"]),**x}
        run(O+f"{m}.{tag}.jsonl",rows,f,"sample_idx")
