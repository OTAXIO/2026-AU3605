import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['MKL_NUM_THREADS']='2'
from data import *
from sklearn.metrics import roc_auc_score
import sys
s=split()
folder=out/'D'
size=512
def small(k,name):
    im=read(out/'pipeline'/k/(name+'.png'))
    return cv.resize(im[:,:,1],(size,size),interpolation=cv.INTER_AREA)
def field(k):
    v=small(k,'field')==255
    return cv.erode(v.astype('uint8'),cv.getStructuringElement(cv.MORPH_ELLIPSE,(15,15)),iterations=2)>0
def restore(a,mask):
    x=np.zeros(mask.shape,'float32');x[mask]=a
    return x
def fit(name,keys,common):
    X=np.stack([small(k,name)[common] for k in keys]).astype(float)
    mu=X.mean(0);X-=mu
    w,v=np.linalg.eigh(X@X.T)
    w=w[:0:-1];v=v[:,:0:-1]
    assert w[-1]>0
    u=(v.T@X)/np.sqrt(w[:,None])
    np.savez(folder/(name+'_pca.npz'),mean=mu,components=u,ratio=w/w.sum(),mask=common)
    for i,z in enumerate([mu,*u[:12]]):
        if i:
            z=127+100*z/np.percentile(np.abs(z),99)
        cv.imwrite(str(folder/f'{name}_component{i:02d}.png'),restore(z,common).clip(0,255).astype('uint8'))
def project(g,valid,pc,n):
    region=pc['mask']
    v=valid&region
    mu=pc['mean'];u=pc['components'][:n]
    x=g[region].astype(float)-mu
    x[~valid[region]]=0
    rec=restore(mu+(u@x)@u,region)
    rec[~v]=0
    return rec,(g-rec)*v,v

def detect(g,delta,valid):
    # Treat neighboring bright and dark components separately.
    cand=(np.abs(delta)>40)&valid
    accepted=np.zeros(g.shape,np.uint8)
    ring_kernel=np.ones((3,3),np.uint8)
    for polarity in (1,-1):
        num,label,stats,_=cv.connectedComponentsWithStats(((delta*polarity>40)&valid).astype('uint8'),connectivity=8)
        for j in range(1,num):
            x,y,w,h,n=stats[j]
            if n<5:continue
            sl=np.s_[max(0,y-2):y+h+2,max(0,x-2):x+w+2]
            blob=label[sl]==j
            ring=(cv.dilate(blob.astype('uint8'),ring_kernel,iterations=2)>0)&~cand[sl]&valid[sl]
            if not ring.any():continue
            L=float(g[sl][ring].mean())
            contrast=abs(float(g[sl][blob].mean())-L)
            threshold=.1*min(max(L,30.),180.)
            if L>180:threshold*=10**min(2.,10/(256-L)-10/76)
            if contrast>=threshold:accepted[sl][blob]=1
    opened=cv.morphologyEx(accepted,cv.MORPH_OPEN,cv.getStructuringElement(cv.MORPH_ELLIPSE,(3,3)))
    _,labels,stats,_=cv.connectedComponentsWithStats(opened,connectivity=8)
    keep=stats[:,cv.CC_STAT_AREA]>=5;keep[0]=False
    final=keep[labels]
    return cand,accepted>0,final,int(keep.sum())
def images(path,name,rec,delta):
    for suffix,val in [('recon',rec),('residual',np.abs(delta))]:
        cv.imwrite(str(path/f'{name}_{suffix}.png'),val.clip(0,255).astype('uint8'))
def overlay(path,name,delta,cand,passed,mask):
    original=cv.resize(read(path/(name+'.png')),(size,size),interpolation=cv.INTER_AREA)
    for suffix,b in [('candidate',cand),('contrast',passed),('binary',mask)]:
        cv.imwrite(str(path/(suffix+'.png')),b.astype('uint8')*255)
    for sign,col in [(1,(0,225,255)),(-1,(255,200,0))]:
        contours,_=cv.findContours((mask&(delta*sign>0)).astype('uint8'),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
        cv.drawContours(original,contours,-1,col,1)
    cv.imwrite(str(path/'overlay.png'),original)
def run(evaluate=False):
    train=s['PCA_fit'];hold=s['PCA_holdout']
    if not evaluate:
        common=np.logical_and.reduce([field(k) for k in train])
        assert common.sum()>0
        cv.imwrite(str(folder/'common.png'),common.astype('uint8')*255)
        for name in ['normalized','repaired']:fit(name,train,common)
    keys=hold+(s['IDRiD']+s['HRF'] if evaluate else [])
    rows=[];summaries=[]
    for name in ['normalized','repaired']:
        with np.load(folder/(name+'_pca.npz')) as stored:pc=dict(stored)
        ratio=pc['ratio'].cumsum()
        print(name,'common',int(pc['mask'].sum()),'variance',ratio[[4,14,29,33]],flush=True)
        for k in keys:
            path=out/'pipeline'/k
            g=small(k,name);valid=field(k)
            group='normal_val' if k in hold else 'IDRiD' if k.startswith('I') else k.split('_')[-1]
            for n in [5,10,15,20,30,34]:
                rec,delta,v=project(g,valid,pc,n)
                res=np.abs(delta[v])
                row=dict(key=k,group=group,method=name,components=n,variance=ratio[n-1],
                         valid=v.sum()/pc['mask'].sum(),mae=res.mean(),p99=np.percentile(res,99) if res.size else np.nan,
                         fraction=(res>20).mean())
                rows.append(row)
                if n!=34:continue
                images(path,name,rec,delta)
                if name=='repaired':
                    cand,passed,mask,num=detect(g,delta,v)
                    overlay(path,name,delta,cand,passed,mask)
                    count=int(mask.sum())
                    summaries.append(dict(key=k,group=group,valid=int(v.sum()),raw=int(cand.sum()),contrast=int(passed.sum()),
                        regions=num,bright=int((mask&(delta>0)).sum()),dark=int((mask&(delta<0)).sum()),
                        score=count,positive=int(count>5),unique=int(k not in s['IDRiD'] or k in s['unique_IDRiD'])))
    phase='evaluation' if evaluate else 'validation'
    savecsv(folder/f'{phase}_residuals.csv',rows)
    savecsv(folder/f'{phase}_scores.csv',summaries)
    if evaluate:
        groups=[]
        for unique in [False,True]:
            sub=[r for r in summaries if r['group'] in ['normal_val','IDRiD'] and (not unique or r['unique'])]
            y=np.array([r['group']=='IDRiD' for r in sub])
            score=np.array([r['score'] for r in sub])
            groups.append(dict(deduplicated=unique,n=len(sub),auc=roc_auc_score(y,score),
                               accuracy=np.mean((score>5)==y),sensitivity=np.mean(score[y]>5),specificity=np.mean(score[~y]<=5)))
        savecsv(folder/'proxy_groups.csv',groups)
    print(phase,'normal validation scores',[(r['key'],r['score']) for r in summaries[:4]])
if __name__=='__main__':run('--evaluate' in sys.argv)
