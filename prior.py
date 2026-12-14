"""Descriptive fold-wise sensitivity analysis. Never modifies the trained model."""
from current_run import require_current
require_current()
from train_a import *

rows=[];summary=[]
for f in s['folds']:
    pts=np.stack([np.load(cache/(k+'.npz'))['xy'] for k in f['train']])
    mu_dist=np.linalg.norm(pts[:,1]-pts[:,0],axis=1)
    mu,sd=float(mu_dist.mean()),float(mu_dist.std(ddof=1))
    keys=f['val']
    x,y=batch(keys)
    net=model(True,True,f['fold'])
    with torch.no_grad():
        z=torch.cat([logits_a(net,u) for u in x.split(16)])
    p=decode(z)
    g=torch.arange(64,device=device)*4
    distance=((g[None,:,None]-p[:,0,1,None,None])**2+(g[None,None,:]-p[:,0,0,None,None])**2).sqrt()
    penalty=.5*((distance-mu)/sd)**2
    for weight in [0,.25,.5,1.,2.]:
        h=z.clone()
        h[:,1]-=weight*penalty
        q=decode(h)
        e=(q-y).norm(dim=-1)[:,1]
        summary.append(dict(fold=f['fold'],mu=mu,sd=sd,weight=weight,val=float(e.mean())))
        for k,xy,error in zip(keys,q[:,1].cpu().numpy(),e.tolist()):
            inv=cv.invertAffineTransform(np.load(cache/(k+'.npz'))['M'])
            coord=inv[:,:2]@xy+inv[:,2]
            rows.append(dict(key=k,fold=f['fold'],weight=weight,error256=error,
                             error_px=np.linalg.norm(coord-fo[k]),x=coord[0],y=coord[1]))
savecsv(out/'A'/'posthoc_prior.csv',rows)
dump(out/'A'/'prior.json',summary)
