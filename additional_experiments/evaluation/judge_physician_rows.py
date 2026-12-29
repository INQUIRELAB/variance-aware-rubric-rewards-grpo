"""Judge against physicians: HealthBench rows labelled heart-related, each a saved answer that 2 or more physicians marked as meeting or not meeting one rubric.
Same published judge prompt; the question is the whole conversation, the criterion is the rubric text. Resumes. env as judge_answers.py. usage: judge_physician_rows.py rows.jsonl workers out.jsonl"""
import sys,json,os,threading
from concurrent.futures import ThreadPoolExecutor
a=sys.argv; rows,w,out=a[1:4]; sys.argv=["judge_answers.py","/dev/stdin","1"]; sys.stdin=open("/dev/null")
src=open("judge_answers.py").read().split("I=json.load")[0]; exec(src)
R=[json.loads(l) for l in open(rows)]; done={json.loads(l)["i"] for l in open(out)} if os.path.exists(out) else set(); L=threading.Lock()
with open(out,"a") as h, ThreadPoolExecutor(int(w)) as ex:
    def one(r):
        x=g["judge_response"](r["completion"],r["question"],[{"criterion":r["rubric"],"points":1}])
        with L: h.write(json.dumps({"i":r["i"],"verdict":x["criteria_results"][0]["verdict"]})+"\n"); h.flush()
    list(ex.map(one,[r for r in R if r["i"] not in done]))
print(os.path.basename(out),"rows",sum(1 for _ in open(out)),flush=True)
