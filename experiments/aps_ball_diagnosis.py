"""Mechanism audit of frozen granular-ball score; no test-set tuning."""
from pathlib import Path
import zipfile
import numpy as np,pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import average_precision_score,roc_auc_score
from redesigned_score import redesigned_score

HERE=Path(__file__).resolve().parent
with zipfile.ZipFile(HERE.parent/'aps421.zip') as z:
    tr=pd.read_csv(z.open('aps_failure_training_set.csv'),skiprows=20,na_values='na',low_memory=False)
    te=pd.read_csv(z.open('aps_failure_test_set.csv'),skiprows=20,na_values='na',low_memory=False)
y=(tr.pop('class')=='pos').to_numpy(dtype=int)
yt=(te.pop('class')=='pos').to_numpy(dtype=int)
rows=[]
for size in (1500,3000,5000):
    for seed in (110,211,312):
        ix,_=train_test_split(np.arange(len(y)),train_size=size,stratify=y,random_state=seed)
        imp=SimpleImputer(strategy='median',keep_empty_features=True)
        a,b=imp.fit_transform(tr.iloc[ix]),imp.transform(te)
        scaler=MinMaxScaler(clip=True);a,b=scaler.fit_transform(a),scaler.transform(b)
        a=np.nan_to_num(a,nan=0,posinf=0,neginf=0)
        b=np.nan_to_num(b,nan=0,posinf=0,neginf=0)
        for stop,flag in [('Original',False),('Minority-aware',True)]:
            combined,local,ball,diag=redesigned_score(a,b,y[ix],return_diagnostics=True,minority_split=flag)
            rows.append(dict(train_n=size,seed=seed,stop=stop,train_positive=int(y[ix].sum()),
                             combined_ap=average_precision_score(yt,combined),
                             ball_ap=average_precision_score(yt,ball),
                             ball_auc=roc_auc_score(yt,ball),
                             ball_mean_positive=float(np.mean(ball[yt==1])),
                             ball_mean_negative=float(np.mean(ball[yt==0])),
                             ball_sd=float(np.std(ball)),**diag))
            print('done',size,seed,stop,'balls',diag['ball_count'],'effective',round(diag['effective_balls_median'],2),flush=True)
pd.DataFrame(rows).to_csv(HERE/'aps_ball_diagnosis.csv',index=False)
print(pd.DataFrame(rows).groupby(['train_n','stop'])[['ball_count','ball_size_median','balls_with_positive','effective_balls_median','max_kernel_weight_median','ball_ap','combined_ap']].mean().round(3).to_string(),flush=True)
