"""Questions for ask_model.py: (1) are the synthetic reasoning traces right, (2) second, independent labelling of the heart filter."""
import json,sys,random,pandas as pd
D=sys.argv[1]+'/'; rd=lambda f:[json.loads(l) for l in open(D+f,encoding='utf-8')]
rar=rd('rar.jsonl'); w=lambda f,R:(open(D+f,'w',encoding='utf-8',newline='\n').writelines(json.dumps(r)+'\n' for r in R),print(f,len(R)))
w('q_trace.jsonl',[{'i':k,'prompt':f"""You are checking a reasoning text that was written by another model for a medical question. The reference answer is given and should be taken as correct.

Question: {r['question']}

Reference answer: {r['reference_answer']}

Reasoning text: {r['synthetic_reasoning']}

Judge the reasoning text only. Reply with ONLY valid JSON:
{{"conclusion": "agrees" or "disagrees" or "no_conclusion" (does the reasoning lead to the same main answer as the reference), "factual_error": "none" or "minor" or "serious" (a medical statement that is wrong; serious if it could change management), "note": "one short sentence, name the error if any"}}"""} for k,r in enumerate(rar)])
def heart(q): return f"""Decide whether a medical question is about the heart or circulation. Count as YES: heart disease or symptoms that commonly suggest it (chest pain, palpitations, fainting), blood pressure, heart rhythm, valves, congenital heart disease, heart failure, cardiac arrest and resuscitation, ECG, cardiovascular medicines or risk factors. Count as RELATED if the heart or circulation matters for a good answer but is not the main subject. Otherwise NO.

Question: {q}

Reply with ONLY valid JSON: {{"label": "YES" or "RELATED" or "NO", "reason": "a few words"}}"""
raw=pd.concat([pd.read_parquet(f'{D}raw/{s}.parquet') for s in('train','val','test')]); kept={r['question'].strip() for r in rar}
left=sorted({q.strip() for q in raw.question}-kept); random.seed(0); left=random.sample(left,1000); K=sorted(kept)
I={i['prompt_id']:i for i in json.load(open('items.json',encoding='utf-8'))}
w('q_filter.jsonl',[{'i':f'kept{j}','prompt':heart(q)} for j,q in enumerate(K)]+[{'i':f'left{j}','prompt':heart(q)} for j,q in enumerate(left)]+[{'i':'test_'+p,'prompt':heart(x['prompt'])} for p,x in I.items()])
json.dump({'kept':K,'left':left},open(D+'filter_key.json','w',encoding='utf-8'))
json.dump({'train':K,'test':[x['prompt'] for x in I.values()]},open(D+'emb_in.json','w',encoding='utf-8'))
