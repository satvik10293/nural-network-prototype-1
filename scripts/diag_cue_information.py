"""EXPLORATORY post-hoc diagnostic (not pre-registered): how much cue information reaches the go window?
Fixed initial weights, no noise, eval trials (4 cues x 5 delays, Task A), seeds 1-10.
between/within = mean distance of cue centroids from grand centroid / mean within-cue spread (E+I rates, go window).
decode = leave-one-delay-out nearest-centroid accuracy. distinct_choices = number of different argmax outputs over 20 trials."""
import numpy as np, sys
sys.path.insert(0,'.')
from neurogenesis.exp001b import Learner, GROUPS
from neurogenesis.tasks import trial_inputs, GO_STEPS, eval_trials
g={x.name:x for x in GROUPS}
for mem in ("C_three_factor","D_dual_memory"):
  res=[]
  for seed in range(1,11):
    L=Learner(seed,g[mem]); net=L.net
    feats={}; outs={}
    for c,d in eval_trials():
        net.reset(); seq=trial_inputs(c,0,d); E=[];O=[]; cuepeak=0
        for k,ext in enumerate(seq):
            x,r=net.step(ext,0.0)
            if k<2: cuepeak=max(cuepeak, np.abs(r-net.rest_state.r).max())
            if k>=len(seq)-GO_STEPS: E.append(r[:16]);O.append(r[net.out])
        feats[(c,d)]=np.mean(E,0); outs[(c,d)]=np.mean(O,0)
    F=np.array([feats[k] for k in feats]); y=np.array([k[0] for k in feats])
    # between-cue vs within-cue spread
    cent=np.array([F[y==c].mean(0) for c in range(4)])
    between=np.linalg.norm(cent-cent.mean(0),axis=1).mean()
    within=np.mean([np.linalg.norm(F[y==c]-cent[c],axis=1).mean() for c in range(4)])
    # leave-one-delay-out nearest centroid
    ds=np.array([k[1] for k in feats]); acc=[]
    for dd in set(ds):
        tr=ds!=dd; ce=np.array([F[tr&(y==c)].mean(0) for c in range(4)])
        pred=np.argmin(((F[~tr][:,None]-ce)**2).sum(-1),1); acc.append((pred==y[~tr]).mean())
    O=np.array([outs[k] for k in outs]); choice=O.argmax(1)
    res.append((between,within,np.mean(acc),len(set(choice)),cuepeak))
  r=np.array(res); print(mem,"between %.2e within %.2e decode %.2f distinct_choices %.1f cue-step max|dr| %.3f"%tuple(r.mean(0)))
