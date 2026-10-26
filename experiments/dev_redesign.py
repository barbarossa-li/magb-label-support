"""Development-only check; no parameter search."""
from sklearn.metrics import roc_auc_score,average_precision_score
from heldout_experiments import DATA,prepare
from redesigned_score import redesigned_score
import numpy as np
for name,(loader,rare) in DATA.items():
    auc=[];ap=[]
    for seed in range(5):
        X,Y,y,z=prepare(loader,rare,seed)
        s=redesigned_score(X,Y,y)
        auc.append(roc_auc_score(z,s));ap.append(average_precision_score(z,s))
    print(name,round(np.mean(auc),3),round(np.mean(ap),3))
