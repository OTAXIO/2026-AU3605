from train_a import batch
from train_c import *
size=640
ref='D24'
def image(k):
    if k.startswith('I'):
        im=read(imgs[k],cv.IMREAD_REDUCED_COLOR_4)
        return cv.resize(im,(800,round(800*im.shape[0]/im.shape[1])),interpolation=cv.INTER_AREA)
    im=read(imgs[k])
    if k.startswith('H'):im=cv.resize(im,(832,round(832*im.shape[0]/im.shape[1])),interpolation=cv.INTER_AREA)
    return im
def apply(m,p):return cv.transform(np.array([p],np.float64),m)[0]
def similarity(p,t):
    u=p[1]-p[0]; v=t[1]-t[0]
    flip=np.diag([1. if u[0]*v[0]>=0 else -1.,1.])
    a,b=flip@u
    mat=np.array([[v[0],-v[1]],[v[1],v[0]]])@np.array([[a,b],[-b,a]])@flip/(u@u)
    return np.column_stack((mat,t[0]-mat@p[0]))
def warp(im,m,mask=False):
    return cv.warpAffine(im,m,(size,size),flags=cv.INTER_NEAREST if mask else cv.INTER_LINEAR)
def cdf(a):
    counts=np.bincount(a,minlength=256)
    return counts.cumsum()/counts.sum()
def moment(a,b):
    std=a.std()
    scale=b.std()/std if std>1e-6 else 0.0
    return np.clip(np.rint((a.astype(float)-a.mean())*scale+b.mean()),0,255).astype('uint8')
def color(x,v,reference):
    a=x[v]; b=reference
    lin=np.zeros_like(x);hm=np.zeros_like(x)
    for i in range(3):
        lin[:,:,i][v]=moment(a[:,i],b[:,i])
        ca,cb=cdf(a[:,i]),cdf(b[:,i])
        lut=np.abs(ca[:,None]-cb[None]).argmin(1).astype('uint8')
        hm[:,:,i][v]=lut[a[:,i]]
    def err(z):return np.mean([np.abs(cdf(z[:,:,i][v])-cdf(b[:,i])).sum() for i in range(3)])
    return lin,hm,[err(z) for z in [x,lin,hm]]
def landmarks(keys):
    pp={}
    for i in range(1,6):
        d=np.load(out/'A'/f'fold{i}'/'oof.npz')
        pp.update(zip(d['keys'].tolist(),d['pred']))
    other=[k for k in keys if k not in pp]
    if other:
        assert all(not s['fold_for'].get(k,0) for k in other)
        ms=[model(True,True,i) for i in range(1,6)]
        x,_=batch(other)
        pred=torch.cat([ensemble(ms,u) for u in x.split(16)]).cpu().numpy()
        pp.update(zip(other,pred))
    return pp
def run():
    keys=s['PCA_fit']+s['PCA_holdout']
    if '--evaluate' in sys.argv:keys+=s['IDRiD']+s['HRF']
    pp=landmarks(keys);target=pp[ref].astype(float)*2.5
    ri=image(ref)
    def matrices(k,im):
        d=np.load(cache/(k+'.npz')); M=d['M'].copy()
        M[:,:2]*=d['shape']/[im.shape[1],im.shape[0]]
        L=similarity(pp[k],target)
        return M,L,L@np.vstack([M,[0,0,1]])
    _,_,T=matrices(ref,ri)
    r=warp(ri,T);rv=warp(fov(ri),T,True)>0
    cv.imwrite('results/B/reference.png',r)
    cv.imwrite('results/B/reference_field.png',rv.astype('uint8')*255)
    dump('results/B/reference.json',dict(key=ref,points=target.tolist()))
    loc=[];brows=[];coords=[]
    templates={}
    for fold in s['folds']:
        tr=np.stack([np.load(cache/(k+'.npz'))['xy'] for k in fold['train']])
        templates[fold['fold']]=[tr[(tr[:,0,0]<tr[:,1,0])==side].mean(0) for side in [False,True]]
    for k in keys:
        im=image(k);d=np.load(cache/(k+'.npz'))
        M,L,T=matrices(k,im)
        p=pp[k]; q=d['xy']
        coords.append(dict(key=k,od_x=p[0,0],od_y=p[0,1],fo_x=p[1,0],fo_y=p[1,1],dist=np.linalg.norm(p[0]-p[1])))
        aligned=warp(im,T)
        v=warp(fov(im),T,True)>0
        lin,hm,errs=color(aligned,v,r[rv])
        phase='oof' if k in od else 'fit' if k in s['PCA_fit'] else 'val' if k in s['PCA_holdout'] else 'external'
        brows.append(dict(key=k,phase=phase,raw=errs[0],linear=errs[1],hist=errs[2],coverage=v.mean()))
        if k in od:
            a=apply(cv.invertAffineTransform(d['M']),p)
            truth_xy=np.array([od[k],fo[k]])
            rel=np.linalg.norm(truth_xy[0]-truth_xy[1])
            er=np.linalg.norm(a-truth_xy,axis=1)
            template=templates[s['fold_for'][k]][int(p[0,0]<p[1,0])]
            baseline=np.linalg.norm(template-q,axis=1)
            canonical=q.copy()
            if p[0,0]<p[1,0]:canonical[:,0]=256-canonical[:,0]
            before=np.linalg.norm(canonical*2.5-target,axis=1)
            after=np.linalg.norm(apply(L,q)-target,axis=1)
            row=dict(key=k,phase=phase)
            for i,name in enumerate(['od','fo']):
                for metric,z in [('px',er),('nme',er/rel),('base',baseline),('net',np.linalg.norm(p-q,axis=1)),('before',before),('after',after)]:
                    row[name+'_'+metric]=z[i]
                row[name+'_x'],row[name+'_y']=a[i]
            loc.append(row)
        np.savez(cache/(k+'_B.npz'),T=T,M=M,L=L,aligned=aligned,lin=lin,hm=hm,v=v,p=p,q=q)
    if loc:savecsv(out/'A'/'metrics.csv',loc)
    savecsv(out/'A'/'points256.csv',coords);savecsv(out/'B'/'metrics.csv',brows)
    print('reference',target)
    for rows in (loc,brows):
        for part in sorted(set(r['phase'] for r in rows)):
            print(part,{k:round(float(np.mean([r[k] for r in rows if r['phase']==part])),4) for k in rows[0] if k not in ['phase','key']})
    print('separation',[(r['key'],round(r['dist'])) for r in coords if not 60<r['dist']<125])
if __name__=='__main__':run()
