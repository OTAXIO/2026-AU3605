from align import *
def blackhat(im):
    g=cv.createCLAHE(2.0,(8,8)).apply(im[:,:,1])
    return cv.morphologyEx(g,cv.MORPH_BLACKHAT,cv.getStructuringElement(cv.MORPH_ELLIPSE,(15,15)))
def choose(val):
    rows=[];settings={}
    for i,(method,levels) in enumerate([('blackhat',range(4,45,2)),('unet',np.arange(.1,.91,.025))]):
        temp=[]
        for t in levels:
            a=np.mean([scores(z[i]>t,y,v)['dice'] for z,y,v in val])
            temp.append(dict(method=method,threshold=float(t),dice=float(a)))
        rows.extend(temp);settings[method]=max(temp,key=lambda r:r['dice'])['threshold']
    savecsv(out/'C'/'calibration.csv',rows);dump(out/'C'/'thresholds.json',settings)
    print('thresholds',settings)
    return settings
def main():
    m=model(False,True)
    val=[]
    if '--evaluate' in sys.argv:
        t=json.loads((out/'C'/'thresholds.json').read_text())
        keys=s['C_test']+s['HRF']+s['IDRiD']
    else:
        for k in s['C_val']:
            im,y,v=load_c(k);val.append(((blackhat(im),infer(m,im)),y,v))
        t=choose(val)
        rows=[]
        for k,((base,p),y,v) in zip(s['C_val'],val):
            for method,mask in [('blackhat',base>t['blackhat']),('unet',p>t['unet'])]:
                rows.append(dict(key=k,method=method,**scores(mask,y,v)))
        savecsv(out/'C'/'validation.csv',rows)
        keys=s['PCA_fit']+s['PCA_holdout']
    rows=[]
    for i,k in enumerate(keys):
        im=image(k);v=fov(im)>0
        prob=infer(m,im)
        pred=(prob>t['unet'])&v
        raw=(blackhat(im)>t['blackhat'])&v
        if '--evaluate' in sys.argv and not k.startswith('I'):
            _,y,field=load_c(k)
            group='DRIVE' if k in s['C_test'] else 'HRF_val' if k in s['C_val'] else 'HRF_train'
            for method,mask in [('blackhat',blackhat(im)>t['blackhat']),('unet',prob>t['unet'])]:
                rows.append(dict(key=k,group=group,method=method,**scores(mask,y,field)))
            if group=='DRIVE':
                second=second_manual(k)
                rows.append(dict(key=k,group=group,method='observer2',**scores(second,y,field)))
        np.savez(cache/(k+'_C.npz'),pred=pred,raw=raw,prob=np.rint(prob*255).astype('uint8'))
        if i%10==0:print(i,k,flush=True)
    if not rows:return
    savecsv(out/'C'/'metrics.csv',rows)
    for grp in ['DRIVE','HRF_val']:
        for method in ['blackhat','unet','observer2']:
            vals=[r['dice'] for r in rows if r['method']==method and r['group']==grp]
            if vals:print(grp,method,np.mean(vals))
def second_manual(k):
    return np.asarray(Image.open(drive/'test'/'2nd_manual'/(k[1:]+'_manual2.gif')).convert('L'))>127
def refresh_observer():
    file=out/'C'/'metrics.csv'
    rows=list(csv.DictReader(file.open()))
    for r in rows:
        if r['method']=='observer2':
            k=r['key']; r.update(scores(second_manual(k),*truth(k)))
    savecsv(file,rows)
    print(np.mean([r['dice'] for r in rows if r['method']=='observer2']))
if __name__=='__main__':
    if '--refresh-observer' in sys.argv:refresh_observer()
    else:main()
