from align import *
def dil(mask,r=1):
    return cv.dilate(mask.astype('uint8'),cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*r+1,2*r+1)))>0
def repair(im,mask):
    return cv.inpaint(im,mask.astype('uint8'),3,cv.INPAINT_TELEA)
def put(folder,name,a):
    if a.dtype==bool:a=a.astype('uint8')*255
    cv.imwrite(str(folder/(name+'.png')),a)
def main():
    metrics=[]
    keys=s['PCA_fit']+s['PCA_holdout']
    if '--evaluate' in sys.argv:keys+=s['HRF']+s['IDRiD']
    for i,k in enumerate(keys):
        b=np.load(cache/(k+'_B.npz'));c=np.load(cache/(k+'_C.npz'))
        folder=out/'pipeline'/k; folder.mkdir(exist_ok=True)
        v=b['v'];T=b['T'];valid=~dil(~v,5)
        x=b['lin']
        mask=warp(c['pred'].astype('uint8'),T,True).astype(bool)&valid
        extended=dil(mask)&valid
        z=repair(x,extended)
        for name,a in [('aligned',b['aligned']),('normalized',x),('matched',b['hm']),('vessels',mask),('inpaint_mask',extended),('repaired',z),('field',v)]:
            put(folder,name,a)
        dump(folder/'geometry.json',dict(matrix=T.tolist(),points256=b['p'].tolist(),source_wh=list(image(k).shape[1::-1])))
        if '--evaluate' in sys.argv and k in s['C_test']:
            y=warp(truth(k)[0].astype('uint8'),T,True).astype(bool)&valid
            faux=np.rot90(y)&valid&~dil(y,3)
            pixel=x.astype(float)
            err=lambda a:np.abs(pixel-a).mean(2)[faux].mean()
            base=cv.GaussianBlur(np.where(faux[:,:,None],0,pixel),(0,0),4)
            weights=cv.GaussianBlur((~faux).astype('float64'),(0,0),4)
            local=base/np.maximum(weights[:,:,None],1e-6)
            zr=repair(x,mask)
            bg=(~dil(y,3))&valid
            for name,m,a in [('original',mask,zr),('dilate1',extended,z)]:
                metrics.append(dict(key=k,method=name,coverage=m[y].mean(),background=m[bg].mean(),
                    area=m.sum()/valid.sum(),change=np.abs(pixel-a)[y].mean(),pseudo_n=int(faux.sum()),
                    smooth_mae=err(local),telea_mae=err(repair(x,faux))))
            put(folder,'truth',y);put(folder,'undilated',zr)
        if i%20==0:print(k,flush=True)
    if not metrics:return
    savecsv(out/'C'/'repair.csv',metrics)
    for case in ['original','dilate1']:
        print(case,{k:round(float(np.mean([m[k] for m in metrics if m['method']==case])),4) for k in metrics[0] if k not in ['key','method']})
if __name__=='__main__':main()
