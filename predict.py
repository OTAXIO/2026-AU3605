"""End-to-end prediction and controlled input perturbations. No annotations needed."""
from current_run import require_current
import pca
from repair import *
from sklearn.metrics import roc_auc_score
from argparse import ArgumentParser
class Predictor:
    def __init__(self):
        require_current()
        self.a=[model(True,True,f['fold']) for f in s['folds']]
        self.c=model(False,True)
        self.t=json.loads((out/'C'/'thresholds.json').read_text())['unet']
        self.target=np.array(json.loads((out/'B'/'reference.json').read_text())['points'])
        r=read(out/'B'/'reference.png')
        self.ref=r[read(out/'B'/'reference_field.png',0)>0]
        with np.load(out/'D'/'repaired_pca.npz') as pc:self.pc=dict(pc)
        self.side=self.pc['mask'].shape[::-1]
    def run(self,im):
        x,y,a,b=cv.boundingRect(fov(im));scale=248/max(a,b)
        M=np.array([[scale,0,128-scale*(x+a/2)],[0,scale,128-scale*(y+b/2)]])
        sm=cv.warpAffine(cv.GaussianBlur(im,(5,5),1.3),M,(256,256))
        p=ensemble(self.a,tensor(features(sm,True))[None])[0].cpu().numpy()
        T=similarity(p,self.target)@np.vstack([M,[0,0,1]])
        f=fov(im)
        v=warp(f,T,True)>0
        lin,_,_=color(warp(im,T),v,self.ref)
        valid=~dil(~v,5)
        raw=(infer(self.c,im)>self.t)&(f>0)
        mask=warp(raw.astype('uint8'),T,True).astype(bool)&valid
        edit=dil(mask)&valid
        z=repair(lin,edit)
        green=cv.resize(z[:,:,1],self.side,interpolation=cv.INTER_AREA)
        field=cv.resize(v.astype('uint8')*255,self.side,interpolation=cv.INTER_AREA)==255
        field=cv.erode(field.astype('uint8'),cv.getStructuringElement(cv.MORPH_ELLIPSE,(15,15)),iterations=2)>0
        rec,delta,use=pca.project(green,field,self.pc,len(self.pc['components']))
        cand,passed,binary,_=pca.detect(green,delta,use)
        return dict(normalized=lin,vessels=mask,inpaint_mask=edit,repaired=z,
                    reconstruction=rec.clip(0,255).astype('uint8'),residual=np.abs(delta),
                    valid=use,candidate=cand,contrast=passed,binary=binary),T,p
def challenge(m):
    rows=[]
    with np.load(out/'D'/'normalized_pca.npz') as pc:pre=dict(pc)
    for k in s['PCA_holdout']:
        im=read(imgs[k])
        delta=np.zeros(im.shape[:2],'float32')
        for j,(x,y) in enumerate([(200,200),(280,200),(360,200),(200,360),(280,360),(360,360)]):
            cv.circle(delta,(x,y),7,30 if j%2 else -30,-1)
        altered=np.clip(im.astype(float)+delta[:,:,None],0,255).astype('uint8')
        a,T,p=m.run(altered)
        mask=warp(delta,T,True)
        use=a['valid']
        values=cv.resize(mask,m.side,interpolation=cv.INTER_NEAREST)
        pix=use&(values!=0)
        score=a['residual']
        raw=cv.resize(a['normalized'][:,:,1],m.side,interpolation=cv.INTER_AREA).astype(float)
        _,raw_delta,_=pca.project(raw,use,pre,len(pre['components']))
        before=np.abs(raw_delta)
        row=dict(key=k,auc=roc_auc_score(pix[use],score[use]),fpr=(score[use&~pix]>20).mean(),
                 raw_auc=roc_auc_score(pix[use],before[use]),raw_fpr=(before[use&~pix]>20).mean(),raw_recall=(before[pix]>20).mean(),
                 recall=(score[pix]>20).mean(),shift=np.linalg.norm(p-np.load(cache/(k+'_B.npz'))['p'],axis=1).mean())
        for name,sign in [('dark',-1),('bright',1)]:
            row[name+'_raw_recall']=(before[use&(values*sign>0)]>20).mean()
            row[name+'_edit']=a['inpaint_mask'][mask*sign>0].mean()
            row[name+'_recall']=(score[use&(values*sign>0)]>20).mean()
        rows.append(row)
        if k in s['PCA_holdout'][:2]:
            folder=out/'D'/k;folder.mkdir(exist_ok=True)
            put(folder,'input',altered)
            for name,val in a.items():put(folder,name,val.astype('uint8') if name=='residual' else val)
    savecsv(out/'D'/'challenge.csv',rows)
    print({k:np.mean([r[k] for r in rows]) for k in rows[0] if k!='key'})
if __name__=='__main__':
    parser=ArgumentParser();parser.add_argument('--challenge',action='store_true')
    parser.add_argument('--input',type=Path);parser.add_argument('--output',type=Path,default=Path('prediction'))
    args=parser.parse_args();m=Predictor()
    if args.challenge:challenge(m)
    else:
        if args.input is None:parser.error('--input is required unless --challenge is set')
        im=read(args.input)
        if im is None:raise FileNotFoundError(f'Unable to read image: {args.input}')
        h,w=im.shape[:2]
        if w>900:im=cv.resize(im,(832,round(832*h/w)),interpolation=cv.INTER_AREA)
        a,T,p=m.run(im);args.output.mkdir(parents=True,exist_ok=True)
        for k,val in a.items():put(args.output,k,val.astype('uint8') if k=='residual' else val)
        T[:,:2]*=[im.shape[1]/w,im.shape[0]/h]
        score=int(a['binary'].sum())
        dump(args.output/'geometry.json',dict(matrix=T.tolist(),points256=p.tolist(),score=score,positive=score>5))

