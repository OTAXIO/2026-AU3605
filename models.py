import sys
from data import *
if Path('.gpu/torch/version.py').exists(): sys.path.insert(0,str(Path('.gpu').resolve()))
import torch
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(6)
device='cuda' if torch.cuda.is_available() else 'cpu'
torch.backends.cudnn.allow_tf32=True
torch.manual_seed(42)
np.random.seed(42)
def tensor(a): return torch.as_tensor(a,dtype=torch.float32,device=device)
def conv(a,b,stride=1):
    return nn.Sequential(nn.Conv2d(a,b,3,stride,1,bias=False),nn.BatchNorm2d(b),nn.ReLU(True))
def block(a,b):
    return nn.Sequential(conv(a,b),conv(b,b))
class UNet(nn.Module):
    def __init__(self,loc=False):
        super().__init__()
        c=16
        self.stem=nn.Sequential(conv(4,c,2),conv(c,c)) if loc else block(2,c)
        self.context=nn.Sequential(nn.Conv2d(8*c,8*c,3,padding=2,dilation=2,bias=False),
                                   nn.BatchNorm2d(8*c),nn.ReLU(inplace=True)) if loc else nn.Identity()
        self.levels=nn.ModuleList(nn.Sequential(nn.MaxPool2d(2),block(i,2*i)) for i in [c,2*c,4*c])
        self.up=nn.ModuleList(block(3*i,i) for i in [4*c,2*c,c])
        self.head=nn.Conv2d(c,2 if loc else 1,1)
    def forward(self,x):
        xs=[self.stem(x)]
        for layer in self.levels: xs.append(layer(xs[-1]))
        x=self.context(xs.pop())
        for layer in self.up:
            x=layer(torch.cat((F.interpolate(x,scale_factor=2),xs.pop()),1))
        return self.head(x).float()
def features(im,loc):
    g=im[:,:,1]
    if loc: g=cv.resize(g,(128,128),interpolation=cv.INTER_AREA)
    v=g>12
    blur=cv.GaussianBlur(g,(0,0),5 if loc else 8)
    hp=g.astype('float32')-blur
    a=cv.createCLAHE(2.0,(8,8)).apply(g).astype('float32')
    a=(a-a[v].mean())/max(a[v].std(),1)
    hp=hp/max(hp[v].std(),1)
    if not loc:return np.stack([a,hp]).clip(-3,3)
    # Suppress vessels before estimating slowly varying illumination around the fovea.
    kernel=lambda r:cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*r+1,2*r+1))
    smooth=cv.medianBlur(g,3)
    closed=cv.morphologyEx(smooth,cv.MORPH_CLOSE,kernel(2)).astype('float32')
    field=v.astype('float32')
    blur=lambda t:cv.GaussianBlur(t,(0,0),9)
    bg=blur(closed*field)/np.maximum(blur(field),.01)
    dark=(bg-closed)*field
    bright=cv.morphologyEx(cv.medianBlur(g,5),cv.MORPH_TOPHAT,kernel(12)).astype('float32')
    def standard(t):return (t-t[v].mean())/max(t[v].std(),1)
    return np.stack([a,hp,standard(dark),standard(bright)]).clip(-3,3)
def model(loc,load=False,fold=None):
    m=UNet(loc).to(device,memory_format=torch.channels_last)
    if load:
        folder=out/'A'/f'fold{fold}' if loc else out/'C'
        m.load_state_dict(torch.load(folder/('final.pt' if loc else 'best.pt'),map_location=device,weights_only=True))
        m.eval()
    return m
def amp():return torch.autocast('cuda',dtype=torch.float16,enabled=device=='cuda')
def update(net,optimizer,scaler,loss):
    optimizer.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.step(optimizer);scaler.update()
def decode(logits):
    b,c,h,w=logits.shape
    idx=logits.flatten(2).argmax(-1)
    px,py=idx%w,idx//w
    grid=torch.arange(w,device=device)
    wt=logits.sigmoid()**2
    wt=wt*((grid-px[:,:,None]).abs()<=3)[:,:,None,:]*((grid-py[:,:,None]).abs()<=3)[:,:,:,None]
    norm=wt.sum((2,3)).clamp_min(1e-9)
    return torch.stack(((wt.sum(2)*grid).sum(2)/norm,(wt.sum(3)*grid).sum(2)/norm),-1)*4
def logits_a(m,x):
    # Output grid covers 4*k in [0, 252], while training flips around x=127 (254-x),
    # so flipped logits sit half a grid cell right of raw flip(3).
    z=m(x.flip(3)).flip(3)
    z=torch.cat((z[...,:1],.5*(z[...,:-1]+z[...,1:])),-1)
    return .5*(m(x)+z)
@torch.no_grad()
def predict_a(m,x):
    return decode(logits_a(m,x))
@torch.no_grad()
def ensemble(ms,x):
    return decode(torch.stack([logits_a(m,x) for m in ms]).mean(0))

