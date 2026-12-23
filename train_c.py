from models import *
import checkpointing
import time
s=split()
def load_c(k):
    im=read(imgs[k]); y,v=truth(k)
    w,h=im.shape[1],im.shape[0]
    if k.startswith('H'):
        size=(832,round(832*h/w))
        im=cv.resize(im,size,interpolation=cv.INTER_AREA)
        y,v=[cv.resize(b.astype('float32'),size,interpolation=cv.INTER_AREA)>.5 for b in (y,v)]
    return im,y,v
def infer(m,im,tta=True):
    x=tensor(features(im,False))[None]
    h,w=x.shape[-2:]
    x=F.pad(x,(0,-w%8,0,-h%8),'reflect')
    with torch.no_grad():
        views=[(),(2,),(3,),(2,3)] if tta else [()]
        p=sum(m(x.flip(d).contiguous(memory_format=torch.channels_last)).sigmoid().flip(d) for d in views)/len(views)
    return p[0,0,:h,:w].cpu().numpy()
def scores(pred,y,v):
    tp=(pred&y&v).sum(); a=(pred&v).sum();b=(y&v).sum()
    return dict(dice=2*tp/(a+b),precision=tp/max(a,1),recall=tp/b,iou=tp/(a+b-tp))
def train():
    path=out/'C'
    print(device,torch.__version__,flush=True)
    trainset=[load_c(k) for k in s['C_train']]
    val=[load_c(k) for k in s['C_val']]
    data=[np.concatenate([features(im,False),y[None],v[None]]) for im,y,v in trainset]
    m=model(False)
    opt=torch.optim.AdamW(m.parameters(),lr=.002)
    epochs=64
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00008)
    scaler=torch.amp.GradScaler('cuda',enabled=device=='cuda')
    start=time.time()
    rng=np.random.default_rng(42)
    history,best_state=checkpointing.restore(path,m,opt,sched,scaler,rng=rng)
    best=-1
    if best_state is not None:
        best=best_state['row']['val_dice']
        torch.save(best_state['weights'],path/'best.pt')
        dump(path/'best.json',best_state['row'])
    def crop(i):
        while True:
            h,w=data[i].shape[-2:]
            y,x=rng.integers([h-127,w-127]);a=data[i][:,y:y+128,x:x+128]
            if a[3].mean()>.65:break
        a=np.rot90(a,rng.integers(4),axes=(1,2))
        if rng.random()<.5:a=a[:,:,::-1]
        return a
    for ep in range(len(history),epochs):
        losses=[];m.train()
        # Each of the 68 training images supplies four random patches every epoch.
        order=rng.permutation(np.tile(np.arange(len(data)),4))
        for start_i in range(0,len(order),8):
            indices=order[start_i:start_i+8]
            batch=tensor(np.stack([crop(i) for i in indices]))
            x,y,v=batch[:,:2],batch[:,2:3],batch[:,3:]
            x=x*(.8+torch.rand(len(indices),2,1,1,device=device)*.4)+.1*torch.randn(len(indices),2,1,1,device=device)
            with amp():z=m(x.contiguous(memory_format=torch.channels_last))
            p=z.sigmoid()
            bce=(F.binary_cross_entropy_with_logits(z,y,reduction='none')*v).sum()/v.sum()
            loss=bce+1-(2*(p*y*v).sum()+1)/(((p+y)*v).sum()+1)
            update(m,opt,scaler,loss);losses.append(loss.detach())
        sched.step();m.eval()
        metrics=[scores(infer(m,im,False)>.5,y,v)['dice'] for im,y,v in val]
        by_source={src:float(np.mean([v for k,v in zip(s['C_val'],metrics) if k.startswith(src)])) for src in 'DSH'}
        dice=np.mean(metrics)
        row=dict(epoch=ep+1,loss=float(torch.stack(losses).mean()),val_dice=float(dice),**by_source)
        if dice>best:
            best=dice
            best_state=dict(row=row,weights={k:t.detach().cpu().clone() for k,t in m.state_dict().items()})
            torch.save(best_state['weights'],path/'best.pt');dump(path/'best.json',row)
        history.append(row);savecsv(path/'history.csv',history)
        if (ep+1)%4==0:checkpointing.save(path,history,m,opt,sched,scaler,rng=rng,best=best_state)
        print(round(time.time()-start,1),row,flush=True)
if __name__=='__main__':train()
