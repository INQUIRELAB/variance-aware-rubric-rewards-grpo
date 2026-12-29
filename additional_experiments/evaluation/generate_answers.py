"""Answers for the 500 published evaluation rows. Data selection, prompts, model loading and sampling settings are run from comprehensive_evaluation.py itself.
usage: generate_answers.py out_dir name=adapter_path|base ...   (all 500 prompts are sent together; the original sent them one by one)"""
import sys,os,json,re,time,logging,types
import pandas as pd
os.makedirs(sys.argv[1],exist_ok=True); S=open("comprehensive_evaluation.py",encoding="utf-8").read()
logging.basicConfig(level=logging.INFO); jobs=dict(a.split("=",1) for a in sys.argv[2:])
def cut(a,b): i=S.index(a); return S[i:S.index(b,i)]
g={"os":os,"json":json,"pd":pd,"logger":logging.getLogger("gen"),"args":types.SimpleNamespace(eval_samples=500,skip_local=False)}
for n in ["reasoning_start","reasoning_end","solution_start","solution_end"]: exec(re.search(rf"(?m)^{n}\s*=.*$",S).group(0),g)
exec(cut("system_prompt = (","# Generic system prompt"),g)
exec(cut('logger.info("Loading test data...")',"# =============================================================================\n# LOAD LOCAL MODEL"),g)
g["LORA_MODELS"]=[{"id":k,"path":v,"display":k} for k,v in jobs.items() if v!="base"]
src=cut("model = None\ntokenizer = None","# =============================================================================\n# GENERATION"); 
u=os.environ.get("GPU_UTIL")
if u: src=src.replace("gpu_memory_utilization=0.8",f"gpu_memory_utilization={u}")
exec(src.replace("os.path.exists(os.path.join(sft_path","False and os.path.exists(os.path.join(sft_path"),g)
from vllm import SamplingParams
E=g["eval_dataset"]; P=[]
for i in range(len(E)):
    r=E.iloc[i]; P.append(next((m["content"] for m in r["prompt"] if m.get("role")=="user"),"") if isinstance(r["prompt"],list) else str(r["prompt"]))
json.dump([{"sample_idx":i,"prompt_id":E.iloc[i]["prompt_id"],"prompt":P[i],"rubrics":E.iloc[i]["rubrics"]} for i in range(len(E))],open(sys.argv[1]+"/items.json","w"))
T=[g["tokenizer"].apply_chat_template([{"role":"system","content":g["system_prompt"]},{"role":"user","content":p}],add_generation_prompt=True,tokenize=False) for p in P]
for k,v in jobs.items():
    if v!="base": assert k in g["lora_requests"],k
    t=time.time(); o=g["model"].fast_generate(T,sampling_params=SamplingParams(temperature=0.0,top_k=1,max_tokens=int(os.environ.get("MAX_TOK","1024"))),lora_request=g["lora_requests"].get(k))
    with open(f"{sys.argv[1]}/{k}.jsonl","w") as f:
        for i,x in enumerate(o): f.write(json.dumps({"sample_idx":i,"prompt":P[i][:500],"response":x.outputs[0].text,"finish":x.outputs[0].finish_reason,"tokens":len(x.outputs[0].token_ids)})+"\n")
    print(k,"done",len(o),"empty",sum(not x.outputs[0].text.strip() for x in o),"hit 1024",sum(x.outputs[0].finish_reason=="length" for x in o),f"{time.time()-t:.0f}s",flush=True)
