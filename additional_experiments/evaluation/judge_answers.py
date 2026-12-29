"""Score answers with judge_response() from comprehensive_evaluation.py, unchanged, against the local GPT-OSS-120B. Resumes. usage: judge_answers.py items.json workers file.jsonl ..."""
import sys,os,json,time,threading
from concurrent.futures import ThreadPoolExecutor
from openai import OpenAI
from pydantic import BaseModel
S=open("comprehensive_evaluation.py",encoding="utf-8").read(); i=S.index("class CriterionEvaluation(_PydanticBase)"); j=S.index("# =============================================================================\n# SMOKE TEST",i)
g={"_PydanticBase":BaseModel,"time":time,"groq_client":OpenAI(base_url="http://127.0.0.1:18322/v1",api_key="x",timeout=600,max_retries=8)}
SUF=".judged.jsonl"; PI,PO=map(float,os.environ.get("PRICE",".33,.71").split(","))  # dollars per million tokens in, out
if os.environ.get("GROQ")=="1":  # same request sent to Groq, paced to stay under the account's 250,000 tokens per minute
    SUF=os.environ.get("SUF",".groq.jsonl"); c=OpenAI(base_url="https://api.groq.com/openai/v1",api_key=os.environ["GROQ_API_KEY"],timeout=120,max_retries=10); g["groq_client"]=c
    K=threading.Lock(); nxt=[0.0]; orig=c.chat.completions.create; GAP=1/float(os.environ.get("RPS","2.5")); U=[0,0]
    def paced(**k):
        with K: t0=max(time.time(),nxt[0]); nxt[0]=t0+GAP
        time.sleep(max(0,t0-time.time())); r=orig(**k)
        with K:
            U[0]+=r.usage.prompt_tokens; U[1]+=r.usage.completion_tokens; n=(r.usage.prompt_tokens*PI+r.usage.completion_tokens*PO)/1e6
            LED="groq_spend_usd"+os.environ.get("LED",""); v=(float(open(LED).read()) if os.path.exists(LED) else 0)+n; open(LED,"w").write(repr(v))
            if v>float(os.environ.get("CAP","90")): print("SPENDING CAP reached",v,flush=True); os._exit(3)
        return r
    c.chat.completions.create=paced
JM=os.environ.get("JUDGE_MODEL"); J=S[i:j]
if JM: assert J.count("openai/gpt-oss-120b")==1; J=J.replace("openai/gpt-oss-120b",JM)  # second judge, everything else the same
exec(J,g)
I=json.load(open(sys.argv[1])); L=threading.Lock()
for f in sys.argv[3:]:
    out=f.replace(".jsonl",SUF); done={json.loads(l)["sample_idx"] for l in open(out)} if os.path.exists(out) else set()
    R=[r for r in map(json.loads,open(f,encoding="utf-8")) if r["sample_idx"] not in done]; t=time.time()
    with open(out,"a") as h, ThreadPoolExecutor(int(sys.argv[2])) as ex:
        def one(r):
            it=I[r["sample_idx"]]; assert it["prompt"][:500]==r["prompt"],r["sample_idx"]
            x=g["judge_response"](r["response"],it["prompt"],it["rubrics"])
            bad=sum(c["verdict"]=="error" for c in x["criteria_results"])
            with L: h.write(json.dumps({"sample_idx":r["sample_idx"],"empty":not r["response"].strip(),"errors":bad,**x})+"\n"); h.flush()
        list(ex.map(one,R))
    A=[json.loads(l) for l in open(out)]; print(os.path.basename(f),"rows",len(A),"pass %.3f"%(sum(a["score"] for a in A)/len(A)),"criteria",sum(a["num_criteria"] for a in A),"judge errors",sum(a["errors"] for a in A),f"{time.time()-t:.0f}s",(f"${(U[0]*PI+U[1]*PO)/1e6:.2f} total" if os.environ.get("GROQ")=="1" else ""),flush=True)
