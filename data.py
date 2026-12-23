from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import csv,json,cv2 as cv,numpy as np
from PIL import Image
cv.setNumThreads(1)
base=Path('reference')
idr=base/'大作业二-视盘标注'
drive=base/'大作业二-血管抽取DRIVE'
hrf=base/'大作业二-血管分割all_retina_images'
if not hrf.exists() and (base/'大作业二-血管分割all retina images').exists():
    hrf=base/'大作业二-血管分割all retina images'
imgs={p.stem:p for p in idr.rglob('IDRiD_*.jpg')}
for p in drive.glob('*/images/*.tif'):imgs['D'+p.name[:2]]=p
if (hrf/'images').exists():
    for p in (hrf/'images').iterdir():
        if p.suffix.lower()=='.jpg':imgs['H'+p.stem]=p
def coords(t):
    return {r[0]:[float(x) for x in r[1:3]] for r in list(csv.reader(next(idr.glob('*'+t+'*.csv')).open()))[1:] if r[0]}
od,fo=(coords('OD'),coords('Fovea')) if idr.exists() else ({},{})
out=Path('results')
for d in ('A','B','C','D','pipeline'): (out/d).mkdir(parents=True,exist_ok=True)
cache=Path('cache')
cache.mkdir(exist_ok=True)
for p in cache.glob('S????.png'):imgs[p.stem]=p
def savecsv(path,rows):
    with open(path,'w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def dump(path,obj):
    Path(path).write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf8')
def read(p,mode=cv.IMREAD_COLOR):
    return cv.imdecode(np.fromfile(p,np.uint8),mode)
def truth(k):
    if k.startswith('S'):
        return read(cache/(k+'_manual.png'),0)>127, fov(read(imgs[k]))>0
    if k.startswith('D'):
        n=k[1:]; part=imgs[k].parent.parent
        paths=[part/'1st_manual'/f'{n}_manual1.gif',part/'mask'/f'{n}_{part.name}_mask.gif']
    else:
        paths=[hrf/'manual1'/(k[1:]+'.tif'),hrf/'mask'/(k[1:]+'_mask.tif')]
        return tuple(read(p,cv.IMREAD_GRAYSCALE)>0 for p in paths)
    return tuple(np.asarray(Image.open(p).convert('L'))>0 for p in paths)
def fov(im):
    b=(im[:,:,2]>25).astype('uint8')
    con=max(cv.findContours(b,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0],key=cv.contourArea)
    return cv.drawContours(np.zeros_like(b),[con],0,1,-1)
def prepare(k):
    im=read(imgs[k],cv.IMREAD_REDUCED_COLOR_4 if k.startswith('I') else 1)
    w,h=Image.open(imgs[k]).size
    H,W=im.shape[:2]
    x,y,a,b=cv.boundingRect(fov(im))
    scale=248/max(a,b)
    M=np.array([[scale,0,128-scale*(x+a/2)],[0,scale,128-scale*(y+b/2)]])
    sm=cv.warpAffine(cv.GaussianBlur(im,(5,5),1.3),M,(256,256))
    M[:,0]*=W/w; M[:,1]*=H/h
    xy=cv.transform(np.array([[od[k],fo[k]]],np.float32),M)[0] if k in od else np.zeros((2,2))
    np.savez(cache/(k+'.npz'),im=sm,M=M,xy=xy,shape=[w,h])
    return (k,w,h,x,y,a,b,xy.tolist())
def split():
    return json.loads((out/'split.json').read_text())
def prepare_split():
    import hashlib,tarfile,gzip
    from sklearn.model_selection import GroupKFold
    for archive in next(base.glob('*血管标注')).glob('*.tar'):
        with tarfile.open(archive) as tar:
            for m in tar:
                if not m.name.endswith('.ppm.gz'):continue
                ident=Path(m.name).name.split('.')[0]
                key='S'+ident[2:]
                data=gzip.decompress(tar.extractfile(m).read())
                manual='.ah.' in m.name
                im=cv.imdecode(np.frombuffer(data,np.uint8),0 if manual else 1)
                dest=cache/(key+('_manual' if manual else '')+'.png')
                assert cv.imwrite(str(dest),im)
                if not manual:imgs[key]=dest
    assert len(od)==413 and od.keys()==fo.keys()
    labeled=sorted(od)
    extra=sorted(k for k in imgs if k.startswith('I') and k not in od)
    ids=extra+labeled
    hashes={k:hashlib.sha256(imgs[k].read_bytes()).hexdigest() for k in ids}
    canonical={hashes[k]:k for k in reversed(ids)}
    folds=[];assignment={}
    for i,(tr,va) in enumerate(GroupKFold(5,shuffle=True,random_state=42).split(labeled,groups=[hashes[k] for k in labeled]),1):
        training=[labeled[j] for j in tr];val=[labeled[j] for j in va]
        assert {hashes[k] for k in training}.isdisjoint(hashes[k] for k in val)
        folds.append(dict(fold=i,train=training,val=val))
        for k in val:assignment[hashes[k]]=i
    normal_dir=next(base.glob('*正常*'),None)
    if normal_dir is None:
        raise FileNotFoundError('Missing reference/*正常* directory; see DATA_SOURCES.md')
    normals=sorted('D'+p.name[:2] for p in normal_dir.rglob('*.tif'))
    hold=['D37','D38','D39','D40']
    fit=[k for k in normals if k not in hold]
    hrf_keys=sorted(k for k in imgs if k.startswith('H'))
    stare=sorted(k for k in imgs if k.startswith('S'))
    drive_dev=['D%02d'%i for i in range(21,41)]
    rng=np.random.default_rng(42)
    val=hold.copy()
    for keys in [stare]+[[k for k in hrf_keys if k.endswith('_'+label)] for label in ['dr','g','h']]:
        val.extend(rng.permutation(keys)[:len(keys)//5].tolist())
    training=[k for k in drive_dev+hrf_keys+stare if k not in val]
    test=['D%02d'%i for i in range(1,21)]
    assert (len(training),len(val),len(set(training+val+test)))==(68,17,105)
    assert (len(fit),len(hold),len(ids),len(canonical))==(35,4,467,459)
    for k in training+val:
        im=read(imgs[k]);mask,v=truth(k)
        assert mask.shape==v.shape==im.shape[:2] and 0.005<mask.mean()<.45 and v.mean()>.25,k
    s=dict(seed=42,folds=folds,fold_for={k:assignment.get(hashes[k],0) for k in ids},
           C_train=training,C_val=val,C_test=test,HRF=hrf_keys,STARE=stare,
           PCA_fit=fit,PCA_holdout=hold,IDRiD=ids,unique_IDRiD=list(canonical.values()))
    dump(out/'split.json',s)
    savecsv(out/'idrid_manifest.csv',[dict(key=k,number_2025=i+1,sha256=hashes[k],representative=canonical[hashes[k]],
            fold=s['fold_for'][k],has_center=int(k in od)) for i,k in enumerate(ids)])
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(prepare,ids+normals+hrf_keys))
    print('Folds',[(len(f['train']),len(f['val'])) for f in folds],flush=True)
    print('C',len(training),len(val),len(test),'PCA',len(fit),hold,'IDRiD',len(ids),len(canonical))
if __name__=='__main__':prepare_split()
