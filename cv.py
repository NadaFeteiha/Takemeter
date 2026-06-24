import warnings, json; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer, DataCollatorWithPadding, set_seed
from datasets import Dataset
LM={'analysis':0,'hot_take':1,'reaction':2}; ID2={v:k for k,v in LM.items()}; N=['analysis','hot_take','reaction']
df=pd.read_csv('reviews_raw.csv'); df['label_id']=df['label'].map(LM); df=df.dropna(subset=['label_id']).reset_index(drop=True); df['label_id']=df['label_id'].astype(int)
tok=AutoTokenizer.from_pretrained('distilbert-base-uncased'); dc=DataCollatorWithPadding(tokenizer=tok)
def mk(d): return Dataset.from_pandas(d[['text','label_id']].rename(columns={'label_id':'labels'})).map(lambda e: tok(e['text'],truncation=True,max_length=256),batched=True)
skf=StratifiedKFold(n_splits=5,shuffle=True,random_state=42); accs=[]; f1s={k:[] for k in N}
for fold,(tri,tei) in enumerate(skf.split(df,df['label_id']),1):
    set_seed(42); trd,ted=mk(df.iloc[tri]),mk(df.iloc[tei])
    m=AutoModelForSequenceClassification.from_pretrained('distilbert-base-uncased',num_labels=3,id2label=ID2,label2id=LM)
    a=TrainingArguments(output_dir='./_cv',num_train_epochs=8,per_device_train_batch_size=16,learning_rate=3e-5,weight_decay=.01,warmup_steps=30,logging_steps=200,report_to='none',seed=42,save_strategy='no')
    t=Trainer(model=m,args=a,train_dataset=trd,data_collator=dc); t.train()
    o=t.predict(ted); p=np.argmax(o.predictions,axis=-1); acc=accuracy_score(o.label_ids,p)
    perf=f1_score(o.label_ids,p,labels=[0,1,2],average=None,zero_division=0)
    accs.append(acc); [f1s[N[i]].append(perf[i]) for i in range(3)]
    print(f'fold {fold}: acc={acc:.3f} f1(analysis/hot_take/reaction)={perf[0]:.2f}/{perf[1]:.2f}/{perf[2]:.2f}')
print(f'\nCV accuracy: {np.mean(accs):.3f} +/- {np.std(accs):.3f}')
for k in N: print(f'CV {k} F1: {np.mean(f1s[k]):.3f} +/- {np.std(f1s[k]):.3f}')
json.dump({'cv_accuracy_mean':round(float(np.mean(accs)),4),'cv_accuracy_std':round(float(np.std(accs)),4),
           'cv_f1':{k:[round(float(np.mean(f1s[k])),3),round(float(np.std(f1s[k])),3)] for k in N},
           'fold_accuracies':[round(float(x),4) for x in accs]}, open('cv_results.json','w'), indent=2)
