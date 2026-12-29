"""Answers to multiple-choice heart questions. Same model loading, system prompt and sampling as generate_answers.py (comprehensive_evaluation.py). usage: multiple_choice_answers.py questions.jsonl out_dir name=adapter|base ..."""
import sys,os,json,re,time,logging,types
F,O=sys.argv[1:3]; os.makedirs(O,exist_ok=True); S=open("comprehensive_evaluation.py",encoding="utf-8").read(); logging.basicConfig(level=logging.INFO); jobs=dict(a.split("=",1) for a in sys.argv[3:])
def cut(a,b): i=S.index(a); return S[i:S.index(b,i)]
g={"os":os,"json":json,"logger":logging.getLogger("gen"),"args":types.SimpleNamespace(eval_samples=500,skip_local=False)}
for n in ["reasoning_start","reasoning_end","solution_start","solution_end"]: exec(re.search(rf"(?m)^{n}\s*=.*$",S).group(0),g)
exec(cut("system_prompt = (","# Generic system prompt"),g)
g["LORA_MODELS"]=[{"id":k,"path":v,"display":k} for k,v in jobs.items() if v!="base"]
src=cut("model = None\ntokenizer = None","# =============================================================================\n# GENERATION").replace("gpu_memory_utilization=0.8",f"gpu_memory_utilization={os.environ.get('GPU_UTIL','0.7')}")
exec(src.replace("os.path.exists(os.path.join(sft_path","False and os.path.exists(os.path.join(sft_path"),g)
from vllm import SamplingParams
H={json.loads(l)["i"] for l in open("mcq/a_medqa.jsonl") if json.loads(l).get("label")=="YES"}; Q=[q for q in map(json.loads,open(F)) if q["set"]=="medmcqa" or q["id"] in H]; print("questions",len(Q))
def ask(q): return q["q"]+"\n\n"+"\n".join(f"{k}. {v}" for k,v in zip("ABCD",q["o"]))+"\n\nChoose the single best option. Give the letter of your choice (A, B, C or D) as the final answer."
T=[g["tokenizer"].apply_chat_template([{"role":"system","content":g["system_prompt"]},{"role":"user","content":ask(q)}],add_generation_prompt=True,tokenize=False) for q in Q]
for k,v in jobs.items():
    if os.path.exists(f"{O}/{k}.jsonl"): continue
    if v!="base": assert k in g["lora_requests"],k
    t=time.time(); o=g["model"].fast_generate(T,sampling_params=SamplingParams(temperature=0.0,top_k=1,max_tokens=1024),lora_request=g["lora_requests"].get(k))
    with open(f"{O}/{k}.jsonl","w") as f:
        for q,x in zip(Q,o): f.write(json.dumps({"id":q["id"],"response":x.outputs[0].text,"finish":x.outputs[0].finish_reason,"tokens":len(x.outputs[0].token_ids)})+"\n")
    print(k,"done",len(o),"hit 1024",sum(x.outputs[0].finish_reason=="length" for x in o),f"{time.time()-t:.0f}s",flush=True)
