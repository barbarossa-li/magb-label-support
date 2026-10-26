"""Locked label-assisted granular-ball posterior score."""
import numpy as np
from scipy.spatial.distance import cdist

def redesigned_score(X,Y,y,k=15,theta=.9,delta=.015,return_components=False,minority_split=False,return_diagnostics=False,top_balls=None):
    """Return .5 local positive rate + .5 nearby ball posterior.

    Fit data and labels are exclusively from training. Fixed k=15 and weight=.5.
    Ball representative is nearest density maximum from original ball partition;
    label support is Laplace smoothed; no test label or adaptive threshold.
    """
    n,m=X.shape
    # Pairwise cityblock distances avoid a three-dimensional n x n x m array.
    dist_train=cdist(X,X,metric="cityblock")/m
    dc=max(np.quantile(dist_train[np.triu_indices(n,1)],delta),1e-9)
    rho=np.exp(-np.square(dist_train/dc)).sum(1)
    stack=[np.arange(n)]; balls=[]
    while stack:
        ix=stack.pop()
        counts=np.bincount(y[ix],minlength=2)
        pure_enough=counts.max()/len(ix)>=theta
        if (pure_enough and (not minority_split or counts.min()<=5)) or len(ix)<10:
            balls.append(ix);continue
        c=ix[np.argmax(rho[ix])]; dd=dist_train[ix,c]
        left,right=ix[dd<=dd.mean()],ix[dd>dd.mean()]
        if min(len(left),len(right))<5:balls.append(ix)
        else:stack.extend((left,right))
    centers=np.array([ix[np.argmax(rho[ix])] for ix in balls])
    d=cdist(Y,X,metric='euclidean')/np.sqrt(m)
    nearest=np.argsort(d,axis=1)[:,:k]
    dn=np.take_along_axis(d,nearest,axis=1)
    # Inverse distance weights have a floor based on training median nearest-neighbor gap.
    train_d=cdist(X,X)/np.sqrt(m);np.fill_diagonal(train_d,np.inf)
    floor=max(float(np.median(train_d.min(1))),1e-8)
    w=1/np.maximum(dn,floor)
    local=(w*y[nearest]).sum(1)/w.sum(1)
    base=np.array([(y[ix].sum()+1)/(len(ix)+2) for ix in balls])
    radius=np.array([max(float(np.sqrt(np.mean(np.square(cdist(X[ix],X[[c]],metric='euclidean')/np.sqrt(m))))),floor) for ix,c in zip(balls,centers)])
    db=cdist(Y,X[centers])/np.sqrt(m)
    kernel=np.exp(-.5*np.square(db/radius[None,:]))
    if top_balls is not None and len(balls)>top_balls:
        # A prespecified local posterior: retain the top kernel weights only.
        keep=np.argpartition(kernel,-top_balls,axis=1)[:,-top_balls:]
        trimmed=np.zeros_like(kernel)
        np.put_along_axis(trimmed,keep,np.take_along_axis(kernel,keep,axis=1),axis=1)
        kernel=trimmed
    ball=(kernel@base)/np.maximum(kernel.sum(1),1e-12)
    # Fallback to nearest center if all weights underflow.
    empty=kernel.sum(1)<1e-12
    if empty.any():ball[empty]=base[np.argmin(db[empty],axis=1)]
    combined=.5*local+.5*ball
    if return_diagnostics:
        sizes=np.asarray([len(ix) for ix in balls])
        positives=np.asarray([int(y[ix].sum()) for ix in balls])
        den=np.maximum(kernel.sum(1),1e-12)
        normalized=kernel/den[:,None]
        effective=1/np.maximum(np.square(normalized).sum(1),1e-12)
        diagnostics={
            'ball_count':len(balls),
            'ball_size_median':float(np.median(sizes)),
            'balls_with_positive':int(np.count_nonzero(positives)),
            'balls_with_gt5_positive':int(np.count_nonzero(positives>5)),
            'radius_median':float(np.median(radius)),
            'posterior_max':float(base.max()),
            'effective_balls_median':float(np.median(effective)),
            'max_kernel_weight_median':float(np.median(normalized.max(1))),
            'positive_ball_kernel_mass_median':float(np.median(normalized[:,positives>0].sum(1))),
            'root_majority_purity':float(max(np.bincount(y))/len(y)),
        }
        return combined,local,ball,diagnostics
    return (combined,local,ball) if return_components else combined
