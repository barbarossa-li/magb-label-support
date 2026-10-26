"""Reanalyse saved APS and ODDS rows; profile training on disjoint APS training records.
No official APS test labels are used for the runtime profile. Later reanalysis is exploratory.
"""
from pathlib import Path
from time import perf_counter
import csv,zipfile
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler
from redesigned_score import redesigned_score

HERE=Path(__file__).resolve().parent
aps=pd.concat([pd.read_csv(HERE/'aps_official_test_results.csv'),pd.read_csv(HERE/'aps_training_size_results.csv')],ignore_index=True)
rows=[]
for n,sub in aps.groupby('train_n'):
    for seed,g in sub.groupby('seed'):
        d={r.model:r for r in g.itertuples()}
        local=d.get('Original Local only',d.get('Minority-aware Local only'))
        rows.append(dict(source='APS',train_n=n,seed=seed,delta_stop_ap=d['Minority-aware Combined'].ap-d['Original Combined'].ap,delta_forest_ap=d['Minority-aware Combined'].ap-d['Random forest'].ap,delta_stop_p375=d['Minority-aware Combined'].precision_at_375-d['Original Combined'].precision_at_375,delta_ball_ap=d['Minority-aware Ball only'].ap-d['Original Ball only'].ap,delta_local_ap=d['Minority-aware Combined'].ap-local.ap if local else np.nan))
odds=pd.read_csv(HERE/'odds_holdout_results.csv')
for (ds,seed),g in odds.groupby(['dataset','seed']):
    d={(r.stop,r.component):r.ap for r in g.itertuples()}
    rows.append(dict(source=ds,train_n=int(g.train_n.iloc[0]),seed=seed,delta_stop_ap=d['Minority-aware','Combined']-d['Original','Combined'],delta_forest_ap=np.nan,delta_stop_p375=np.nan,delta_ball_ap=d['Minority-aware','Ball only']-d['Original','Ball only'],delta_local_ap=d['Minority-aware','Combined']-d['Original','Local only']))
pd.DataFrame(rows).to_csv(HERE/'paired_mechanism_reanalysis.csv',index=False)

# Time the actual dense implementation at small stratified budgets with fixed 250 query
# objects from the remaining *official training* records (never from the official test set).
with zipfile.ZipFile(HERE.parent/'aps421.zip') as z:
    original=pd.read_csv(z.open('aps_failure_training_set.csv'),skiprows=20,na_values='na',low_memory=False)
y=(original.pop('class')=='pos').to_numpy(dtype=np.int8)
records=[]
for seed in (110,211):
    for n in (250,500,1000):
        idx,other=train_test_split(np.arange(len(y)),train_size=n,stratify=y,random_state=seed)
        rng=np.random.default_rng(seed+12000)
        query=rng.choice(other,250,replace=False)
        imp=SimpleImputer(strategy='median',keep_empty_features=True)
        fit=imp.fit_transform(original.iloc[idx]); hold=imp.transform(original.iloc[query])
        scaler=MinMaxScaler(clip=True)
        fit=scaler.fit_transform(fit);hold=scaler.transform(hold)
        fit=np.nan_to_num(fit,nan=0,posinf=0,neginf=0);hold=np.nan_to_num(hold,nan=0,posinf=0,neginf=0)
        start=perf_counter()
        scores=redesigned_score(fit,hold,y[idx],minority_split=True)
        seconds=perf_counter()-start
        assert len(scores)==250 and np.isfinite(scores).all()
        records.append(dict(seed=seed,train_n=n,query_n=250,train_positive=int(y[idx].sum()),wall_seconds=seconds))
        print(records[-1],flush=True)
with open(HERE/'aps_runtime_profile.csv','w',newline='') as f:
    w=csv.DictWriter(f,records[0].keys());w.writeheader();w.writerows(records)
