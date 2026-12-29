"""Second heart question set with fixed answers. No AI judge is needed to score it.
A: MedMCQA questions whose own topic label is cardiovascular (single answer, 1,000 at random, seed 42). B: MedQA-USMLE test questions; those about the heart are chosen with the heart question of data_check_questions.py (q_medqa.jsonl for ask_model.py).
usage: multiple_choice_questions.py outdir"""
import sys,os,json,re,pandas as pd
from huggingface_hub import hf_hub_download as d
o=sys.argv[1]; os.makedirs(o,exist_ok=True)
S=open("data_check_questions.py",encoding="utf-8").read()
i=S.index("def heart(q)"); exec(S[i:S.index('"""',S.index('"""',i)+3)+3])
T=["C.V.S","C.V.S.","Cardiovascular system","Cardiovascular System","Heart, Circulation, and Blood","CHF, Angina Pectoris and Myocardial Infarction","Hypeension, Arrhythmias, Dyslipidemia","ECG and Arrhythmias 1","ECG and Arrhythmia 2","ECG and Arrhythmia 3","Electrocardiography","ECG","Valvular hea diseases","Valvular Heart Disease","Pericardium & Heart","Heart & Pericardium","Arrhythmias","Myocardial Infarction","Cardiac Output","Cardiomyopathies","Circulation: Cardiac Output, Venous Return","Cardiac Cycle","Cyanotic Congenital Heart Disease","Rheumatic Hea disease & infective endocarditis","Cardiac disorders","Cardiovascular Radiology","Cardiac and Pericardiac Imaging"]
m=pd.read_parquet(d("openlifescienceai/medmcqa","data/train-00000-of-00001.parquet",repo_type="dataset"))
a=m[m.topic_name.isin(T)&(m.choice_type=="single")].drop_duplicates("question"); a=a[a.question.str.len()>15]; n=len(a); a=a.sample(1000,random_state=42)
R=[{"id":r.id,"set":"medmcqa","topic":r.topic_name,"subject":r.subject_name,"q":r.question.strip(),"o":[r.opa,r.opb,r.opc,r.opd],"a":"ABCD"[r.cop]} for r in a.itertuples()]
q=[json.loads(x) for x in open(d("GBaker/MedQA-USMLE-4-options","phrases_no_exclude_test.jsonl",repo_type="dataset"),encoding="utf-8")]
R+=[{"id":f"medqa{j}","set":"medqa","topic":x.get("meta_info"),"q":x["question"].strip(),"o":[x["options"][k] for k in "ABCD"],"a":x["answer_idx"]} for j,x in enumerate(q)]
with open(o+"/questions.jsonl","w") as h: [h.write(json.dumps(r)+"\n") for r in R]
with open(o+"/q_medqa.jsonl","w") as h: [h.write(json.dumps({"i":r["id"],"prompt":heart(r["q"])})+"\n") for r in R if r["set"]=="medqa"]
print("medmcqa heart topics",n,"kept 1000; medqa",len(q)); print(a.subject_name.value_counts().head(8).to_dict(),a.cop.value_counts().to_dict()); print(R[0]); print(R[1000]); print(heart("TEST")[:1500])
