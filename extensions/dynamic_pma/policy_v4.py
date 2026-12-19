"""Label-free adaptation policies. p and q are consecutive views of each image."""
import numpy as np

def diagnose(p,q,views=8):
    p=np.asarray(p,dtype=np.float64)
    q=np.asarray(q)
    if (p.ndim!=2 or p.shape!=q.shape or len(p)==0 or len(p)%views or
        not np.isfinite(p).all() or not np.isfinite(q).all() or
        p.min()<0 or not np.allclose(p.sum(1),1,atol=1e-5)):
        raise ValueError("Invalid raw or corrected probabilities")
    raw=p.argmax(1)
    conflict=raw!=q.argmax(1)
    confidence=p.max(1)
    entropy=-(p*np.log(p.clip(1e-12,None))).sum(1).mean()/np.log(p.shape[1])
    support=np.eye(p.shape[1])[raw].reshape(-1,views,p.shape[1]).mean(1).max(1).mean()
    reliability=np.clip(((1-entropy)+support+1-conflict.mean())/3,0,1)
    return dict(reliability=float(reliability),conflict_rate=float(conflict.mean()),
                agreement=float(support),entropy=float(entropy),
                discounted_ce_mean=float((1-.8*confidence*conflict).mean()))

def momentum_value(reliability):
    return .85+.14*(1-reliability)

def ce_weights(soft,targets):
    # Works with both torch tensors and numpy arrays (for tests).
    peak=soft.max(axis=-1) if isinstance(soft,np.ndarray) else soft.amax(-1)
    return 1.-.8*peak*(soft.argmax(-1)!=targets.argmax(-1))
