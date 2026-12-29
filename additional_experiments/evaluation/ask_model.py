"""Batch questions to one Groq model, JSON answers, resumes. in: lines {"i":..,"prompt":..}. usage: ask_model.py model price_in,price_out rps in.jsonl out.jsonl"""
import sys,os,json,time,threading
from concurrent.futures import ThreadPoolExecutor
from openai import OpenAI
m,p,rps,f,o=sys.argv[1:]; pi,po=map(float,p.split(',')); c=OpenAI(base_url="https://api.groq.com/openai/v1",api_key=os.environ["GROQ_API_KEY"],timeout=120,max_retries=8)
done={json.loads(l)["i"] for l in open(o)} if os.path.exists(o) else set(); R=[r for r in map(json.loads,open(f)) if r["i"] not in done]; K=threading.Lock(); nx=[0.0]; cost=[0.0]; bad=[0]
with open(o,"a") as h, ThreadPoolExecutor(12) as ex:
    def one(r):
        for k in range(3):
            with K: t=max(time.time(),nx[0]); nx[0]=t+1/float(rps)
            time.sleep(max(0,t-time.time()))
            try:
                x=c.chat.completions.create(model=m,messages=[{"role":"user","content":r["prompt"]}],temperature=0,max_completion_tokens=1500,response_format={"type":"json_object"}); a=json.loads(x.choices[0].message.content)
                with K:
                    cost[0]+=(x.usage.prompt_tokens*pi+x.usage.completion_tokens*po)/1e6; h.write(json.dumps({"i":r["i"],**a})+"\n"); h.flush()
                    if cost[0]>8: print("SPENDING CAP reached",cost,flush=True); os._exit(3)
                return
            except Exception as e: err=str(e)[:150]
        with K: bad[0]+=1; print("failed",r["i"],err,flush=True)
    list(ex.map(one,R))
print(os.path.basename(o),"asked",len(R),"failed",bad[0],"$%.2f"%cost[0],flush=True)
