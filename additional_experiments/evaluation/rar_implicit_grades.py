"""RaR-Implicit's single 1 to 10 grade for the same test answers our criterion scores exist for: six models x 174 prompts, graded twice. Same judge, temperature and prompt as in training (train_rar.py).
Fixed before running, 24 Dec: (1) share of answer pairs of one prompt with the same reward, (2) repeatability: correlation between two rounds of the reward centred within a prompt, and share of ordered pairs that keep their order. Reported either way.
HealthBench rubrics have no labels, so labels are given from the points: 8+ ESSENTIAL, 4 to 7 IMPORTANT, below OPTIONAL, negative PITFALL, must be avoided."""
import json,os,time,threading
from concurrent.futures import ThreadPoolExecutor
from openai import OpenAI
S=open('../training/train_rar.py',encoding='utf-8').read()
def lit(a): i=S.index(a)+len(a); return S[i:S.index('"""',i)]
SYS=lit('system_msg = """'); USR=lit('user_msg = f"""'); I=json.load(open('items.json')); one={}; [one.setdefault(x['prompt_id'],x['sample_idx']) for x in I]
F={'base':'published/base_model_responses','hybrid':'published/grpo_hybrid_responses','complexity':'published/grpo_complexity_responses','sft':'out/sft_only','rar_implicit':'out_impl/rar_implicit','rar_explicit':'out_expl/rar_explicit'}
A={k:{r['sample_idx']:r['response'] or '' for r in map(json.loads,open(f+'.jsonl'))} for k,f in F.items()}
def rub(n):
    o=[]
    for i,r in enumerate(I[n]['rubrics']): p=r['points']; o.append(f"  {i+1}. [{'PITFALL, must be avoided' if p<0 else 'ESSENTIAL' if p>=8 else 'IMPORTANT' if p>=4 else 'OPTIONAL'}] {r['criterion']}")
    return '\n'.join(o)
O='checks/holistic.jsonl'; done={(r['m'],r['n'],r['r']) for r in map(json.loads,open(O))} if os.path.exists(O) else set()
T=[(m,n,r) for r in (1,2) for n in one.values() for m in F if (m,n,r) not in done]; c=OpenAI(base_url="https://api.groq.com/openai/v1",api_key=os.environ["GROQ_API_KEY"],timeout=120,max_retries=8); K=threading.Lock(); nx=[0.]; U=[0,0]; bad=[0]
def f(t):
    m,n,r=t; u=USR.replace('{question}',I[n]['prompt']).replace('{response_text}',A[m][n]).replace('{rubric_list_string}',rub(n)); assert '{' + 'question}' not in u
    for _ in range(3):
        with K: w=max(time.time(),nx[0]); nx[0]=w+1/0.75
        time.sleep(max(0,w-time.time()))
        try:
            x=c.chat.completions.create(model='openai/gpt-oss-120b',messages=[{'role':'system','content':SYS},{'role':'user','content':u}],temperature=.1,max_completion_tokens=2048,response_format={'type':'json_object'}); v=int(json.loads(x.choices[0].message.content)['rating']); assert 1<=v<=10
            with K: U[0]+=x.usage.prompt_tokens; U[1]+=x.usage.completion_tokens; h.write(json.dumps({'m':m,'n':n,'r':r,'v':v})+'\n'); h.flush()
            return
        except Exception as e: err=str(e)[:150]
    with K: bad[0]+=1; print('failed',t,err,flush=True)
with open(O,'a') as h, ThreadPoolExecutor(8) as ex: list(ex.map(f,T))
v=(U[0]*.33+U[1]*.71)/1e6; print('done',len(T),'failed',bad[0],'$%.2f'%v,flush=True)
