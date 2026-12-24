from models import *
import checkpointing
import time
s=split()
def batch(keys):
    arr=[np.load(cache/(k+'.npz')) for k in keys]
    return tensor(np.stack([features(d['im'],True) for d in arr])),tensor(np.stack([d['xy'] for d in arr]))
def train(fold):
    torch.manual_seed(42)
    f=s['folds'][fold-1]
    print(device,torch.__version__,flush=True)
    x,y=batch(f['train']);vx,vy=batch(f['val'])
    m=model(True)
    opt=torch.optim.AdamW(m.parameters(),lr=.003)
    epochs=96;bs=24
    from copy import deepcopy
    ema=deepcopy(m).eval().requires_grad_(False)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.0001)
    scaler=torch.amp.GradScaler('cuda',enabled=device=='cuda')
    grid=torch.arange(64,device=device)*4
    start=time.time()
    path=out/'A'/f'fold{fold}'
    path.mkdir(exist_ok=True)
    history,_=checkpointing.restore(path,m,opt,schedule,scaler,ema=ema)
    for ep in range(len(history),epochs):
        m.train();losses=[]
        for idx in torch.randperm(len(x),device=device).split(bs):
            n=len(idx)
            def rand(*shape):return torch.rand(n,*shape,device=device)*2-1
            angle=rand()*.28; z=1+.15*rand(); c=z*angle.cos();t=z*angle.sin();sign=rand().sign()
            mat=torch.stack([c*sign,-t,t*sign,c],1).view(n,2,2)
            delta=.10*rand(2,1)
            inv=mat.transpose(1,2)/z[:,None,None]**2
            w=F.affine_grid(torch.cat([inv,-inv@delta],2),x[idx].shape,align_corners=False)
            u=F.grid_sample(x[idx],w,align_corners=False)
            channels=u.shape[1]
            u=u*(1+.25*rand(channels,1,1))+.18*rand(channels,1,1)
            points=((y[idx]-127)@mat.transpose(1,2)+128*delta.transpose(1,2))+127
            dx,dy=(grid[None,None,None,:]-points[:,:,:,None]).unbind(2)
            dist=dx[:,:,None,:]**2+dy[:,:,:,None]**2
            target=torch.exp(-dist/(2*6**2))
            with amp():pred=m(u.contiguous(memory_format=torch.channels_last))
            hm=((pred.sigmoid()-target).square()*(1+50*target)).mean((0,2,3))
            # Penalize secondary responses far from the target without prescribing the interpoint distance.
            prob=(pred.flatten(2)*1.5).softmax(-1).view_as(pred)
            expectation=torch.stack(((prob.sum(2)*grid).sum(2),(prob.sum(3)*grid).sum(2)),dim=-1)
            reg=F.smooth_l1_loss((expectation-points)/64,torch.zeros_like(points),beta=.08)
            loss=.40*hm[0]+.60*hm[1]+.015*reg
            update(m,opt,scaler,loss);losses.append(loss.detach())
            with torch.no_grad():
                for old,new in zip(ema.state_dict().values(),m.state_dict().values()):
                    if old.is_floating_point():old.lerp_(new,.05)
                    else:old.copy_(new)
        schedule.step();m.eval()
        pv=torch.cat([predict_a(ema,v) for v in vx.split(24)])
        e=(pv-vy).norm(dim=-1).mean(0).tolist()
        row=dict(epoch=ep+1,loss=float(torch.stack(losses).mean()),val_od=e[0],val_fo=e[1],val_mean=sum(e)/2)
        history.append(row)
        savecsv(path/'history.csv',history)
        if (ep+1)%4==0:checkpointing.save(path,history,m,opt,schedule,scaler,ema=ema)
        print(fold,round(time.time()-start,1),row,flush=True)
    # Final EMA is fixed before looking at out-of-fold scores.
    torch.save(ema.state_dict(),path/'final.pt')
    dump(path/'final.json',row)
    export(fold,ema)
@torch.no_grad()
def export(fold,net):
    """Write out-of-fold predictions and pixel errors of one fold from its final weights."""
    path=out/'A'/f'fold{fold}'
    keys=[k for k in s['IDRiD'] if s['fold_for'][k]==fold]
    xx,_=batch(keys)
    pred=torch.cat([predict_a(net,t) for t in xx.split(24)]).cpu().numpy()
    np.savez(path/'oof.npz',keys=keys,pred=pred)
    metrics=[]
    for k,p in zip(keys,pred):
        if k not in od:continue
        d=np.load(cache/(k+'.npz'))
        q=cv.transform(p[None],cv.invertAffineTransform(d['M']))[0]
        gt=np.array([od[k],fo[k]])
        err=np.linalg.norm(q-gt,axis=1);distance=np.linalg.norm(gt[0]-gt[1])
        metrics.append(dict(key=k,fold=fold,od_px=err[0],fo_px=err[1],od_nme=err[0]/distance,fo_nme=err[1]/distance))
    savecsv(path/'metrics.csv',metrics)
if __name__=='__main__':
    fold=int(sys.argv[1])
    if '--weights' in sys.argv:export(fold,model(True,True,fold))
    else:train(fold)
