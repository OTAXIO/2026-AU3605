from current_run import require_current
require_current(evaluation=True)
from data import *
s=split()
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import pandas as pd
font=Path('C:/Windows/Fonts/msyh.ttc')
if font.exists():font_manager.fontManager.addfont(str(font))
plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'font.size':9,'pdf.fonttype':42,'axes.unicode_minus':False,
    'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#7d858c','axes.linewidth':.6,
    'xtick.color':'#414951','ytick.color':'#414951','axes.labelcolor':'#263342','legend.frameon':False})
dest=Path('report/figures');dest.mkdir(parents=True,exist_ok=True)
blue='#135987';red='#bc4926';teal='#147565'
def finish(fig,name):
    fig.savefig(dest/(name+'.pdf'),bbox_inches='tight',pad_inches=.035,dpi=230)
    plt.close(fig)
def src(k):return np.load(cache/(k+'.npz'))['im']
def get(k,name):return read(out/'pipeline'/k/(name+'.png'))
def grid(name,rows,labels,side=2,keys=None):
    n=len(rows);m=len(rows[0])
    per_cell=bool(labels) and isinstance(labels[0],(list,tuple))
    fig,axs=plt.subplots(n,m,figsize=(m*side,n*side),squeeze=False,gridspec_kw=dict(wspace=.028,hspace=.16 if per_cell else .035))
    for i,row in enumerate(rows):
        for j,z in enumerate(row):
            ax=axs[i,j];ax.set_xticks([]);ax.set_yticks([])
            for sp in ax.spines.values():sp.set_visible(False)
            if z.ndim==2:ax.imshow(z,cmap='inferno',vmin=0,vmax=45)
            else:ax.imshow(z[:,:,::-1])
            if per_cell:ax.set_title(labels[i][j],fontsize=10,pad=5)
            elif i==0:ax.set_title(labels[j],fontsize=10,pad=5)
            if j==0 and keys:ax.set_ylabel(keys[i],fontsize=9)
    finish(fig,name)
def marked(k,truth=True):
    b=np.load(cache/(k+'_B.npz'));im=cv.resize(src(k),(512,512))
    for p in b['p']:cv.drawMarker(im,tuple((p*2).round().astype(int)),(255,255,0),cv.MARKER_CROSS,28,3)
    if truth:
        for q in b['q']:cv.circle(im,tuple((q*2).round().astype(int)),12,(0,255,255),3)
    return im
grid('overview',[[read(out/'B'/'reference.png'),marked('IDRiD_024',False),get('IDRiD_024','aligned')],[get('IDRiD_024',n) for n in ['normalized','vessels','repaired']]],[['(a) 参考图','(b) 原图与两中心','(c) 对齐结果'],['(d) 颜色归一化','(e) 血管分割','(f) 去血管填充']])
grid('loc',[[marked(k) for k in ['IDRiD_301','IDRiD_024','IDRiD_035','IDRiD_015']]],['IDRiD 301','IDRiD 024','IDRiD 035','IDRiD 015'])
def learning(module):
    if module=='A':
        runs=[pd.read_csv(out/'A'/f"fold{f['fold']}"/'history.csv') for f in s['folds']]
        df=pd.concat(runs).groupby('epoch',as_index=False).mean()
        best=None
    else:
        df=pd.read_csv(out/module/'history.csv')
        best=json.loads((out/module/'best.json').read_text())['epoch']
    fig,axes=plt.subplots(1,2,figsize=(7.2,2.05),layout='constrained')
    for i,ax in enumerate(axes):
        ax.grid(axis='y',color='#e1e5e7',lw=.6)
        if best is not None:ax.axvline(best,ls='--',color='#838383',lw=.9)
        ax.set_xlabel('训练轮次')
        if module=='A':
            for fold in runs:
                for metric,col in ([('loss',blue)] if i==0 else [('val_od',blue),('val_fo',red)]):
                    ax.plot(fold.epoch,fold[metric],color=col,alpha=.16,lw=.65)
        if i==0:
            ax.plot(df.epoch,df.loss,color=blue);ax.set_ylabel('训练损失')
            if module=='A':ax.set_yscale('log')
        elif module=='A':
            ax.plot(df.epoch,df.val_od,color=blue,label='视盘');ax.plot(df.epoch,df.val_fo,color=red,label='黄斑')
            ax.set_yscale('log');ax.set_ylabel('验证集误差（像素）');ax.legend()
        else:
            ax.plot(df.epoch,df.val_dice,color=teal);ax.set_ylabel('验证集 Dice')
    finish(fig,module+'curve')
# Weight-only reruns have no epoch history to plot.
if (out/'A'/'fold1'/'history.csv').exists():learning('A')
if (out/'C'/'history.csv').exists():learning('C')
fig,axes=plt.subplots(1,2,figsize=(7.3,2.3),layout='constrained')
target=np.array(json.loads((out/'B'/'reference.json').read_text())['points'])
for i,ax in enumerate(axes):
    coords=[]
    for k in [key for fold in s['folds'] for key in fold['val']]:
        b=np.load(cache/(k+'_B.npz'));p=b['q'].copy()
        if i:p=cv.transform(p[None],b['L'])[0]
        else:
            if b['p'][0,0]<b['p'][1,0]:p[:,0]=256-p[:,0]
            p*=2.5
        coords.append(p)
    for t,col,lab in [(0,blue,'视盘'),(1,red,'黄斑')]:
        ax.scatter(*np.array(coords)[:,t].T,s=12,color=col,alpha=.65,label=lab)
    ax.scatter(*target.T,s=70,c='k',marker='+',lw=1.3)
    ax.set(xlim=(min(180,np.min(coords)-5),max(650,np.max(coords)+5)),ylim=(max(445,np.max(np.array(coords)[:,:,1])+5),min(175,np.min(np.array(coords)[:,:,1])-5)),title=['仅统一左右眼','两中心相似变换'][i]);ax.set_aspect('equal')
    if i==0:ax.legend(ncol=2,loc='upper left',fontsize=8)
finish(fig,'scatter')
k='IDRiD_024'
fig,axs=plt.subplots(2,4,figsize=(8,3.25),gridspec_kw={'height_ratios':[1.8,1]},layout='constrained')
for j,n in enumerate(['reference','aligned','normalized','matched']):
    if not j:im=read(out/'B'/'reference.png');v=read(out/'B'/'reference_field.png',0)>0
    else:im=get(k,n);v=get(k,'field')[:,:,0]>0
    axs[0,j].imshow(im[:,:,::-1]);axs[0,j].axis('off');axs[0,j].set_title(['参考图','对齐后','均值与标准差匹配','直方图匹配'][j],fontsize=10)
    for i,col in enumerate([blue,teal,red]):
        h=np.histogram(im[:,:,i][v],bins=64,range=(0,256),density=True)[0]
        axs[1,j].plot(np.arange(2,256,4),h,color=col,lw=1)
    axs[1,j].set(xticks=[0,128,255],ylim=[0,.055],yticks=[])
finish(fig,'color')
rows=[]
for k in ['D15','H01_dr']:
    y=truth(k)[0];d=np.load(cache/(k+'_C.npz'));pred=d['pred']
    h,w=pred.shape;im=cv.resize(read(imgs[k]),(w,h),interpolation=cv.INTER_AREA)
    if y.shape!=pred.shape:y=cv.resize(y.astype('float32'),(w,h),interpolation=cv.INTER_AREA)>.5
    err=np.zeros_like(im);err[pred&y]=235;err[pred&~y]=(70,90,255);err[y&~pred]=(250,190,25)
    mono=lambda a:cv.cvtColor(a.astype('uint8')*255,cv.COLOR_GRAY2BGR)
    rows.append([a[h//2-132:h//2+132,w//2-132:w//2+132] for a in [im,mono(y),mono(d['raw']),mono(pred),err]])
grid('seg',rows,['原图局部','人工标注','黑帽','U-Net','误差叠加'],keys=['D15','H01 dr'])
df=pd.read_csv(out/'C'/'metrics.csv')
fig,axes=plt.subplots(1,2,figsize=(7.2,1.95),layout='constrained')
for ax,grp in zip(axes,['DRIVE','HRF_val']):
    t=df[df.group==grp].pivot(index='key',columns='method',values='dice').sort_values('blackhat')
    for i,(n,c,l) in enumerate([('blackhat',red,'黑帽'),('unet',blue,'U-Net')]):
        ax.plot(range(1,len(t)+1),t[n],'.-',ms=4,lw=.85,color=c,label=l)
    ax.set(ylabel='Dice',xlabel=('DRIVE 测试集' if grp=='DRIVE' else 'HRF 验证集')+' 图像序号')
    if grp=='DRIVE':ax.legend(loc='lower right',ncol=2,fontsize=8)
finish(fig,'pair')
grid('repair',[[get(k,n)[y:y+185,x:x+185] for n in ['normalized','truth','inpaint_mask','undilated','repaired']] for k,y,x in [('D01',140,335),('D15',265,373)]],['修复前','人工血管','扩张掩膜','原掩膜修复','扩张后修复'],keys=['D01','D15'])
def heat(k,n):return get(k,n)[:,:,0]
normal=s['PCA_holdout'][0]
grid('pca',[[get(normal,n),get(normal,n+'_recon'),heat(normal,n+'_residual')] for n in ['normalized','repaired']],['输入','34 维重构','绝对残差'],keys=['保留血管','去除血管'])
grid('real',[[get(k,'normalized'),get(k,'repaired'),get(k,'repaired_recon'),heat(k,'repaired_residual')] for k in ['H03_dr','IDRiD_024','IDRiD_015']],['归一化','修复后','重构','绝对残差'],keys=['H03 dr','IDRiD 024','IDRiD 015'])
keys=[normal,'IDRiD_024']
grid('candidates',[[get(k,n) for n in ['repaired','candidate','contrast','binary','overlay']] for k in keys],
     ['修复图','残差候选','邻域筛选','形态学清理','轮廓叠加'],keys=keys)
grid('basis',[[read(out/'D'/f'repaired_component{j:02d}.png') for j in range(i,i+4)] for i in (1,5,9)],
     ['第 1 列','第 2 列','第 3 列','第 4 列'],keys=['1–4','5–8','9–12'])
scores=pd.read_csv(out/'D'/'evaluation_scores.csv');residuals=pd.read_csv(out/'D'/'evaluation_residuals.csv')
fig,axes=plt.subplots(1,2,figsize=(7.2,2.3),layout='constrained')
ax=axes[0];bins=np.linspace(0,np.log1p(scores.score.max())+.1,40)
for group,col,lab in [('IDRiD',blue,'IDRiD 来源'),('normal_val',red,'正常验证')]:
    v=np.log1p(scores[scores.group==group].score)
    ax.hist(v,bins=bins,color=col,alpha=.8,label=f'{lab}（{len(v)}）')
ax.axvline(np.log1p(5.5),ls='--',color='#838383',lw=.9);ax.set_yscale('log')
ax.set(xlabel='log(1 + 保留像素数)',ylabel='图像数');ax.legend(fontsize=8)
for name,col,lab in [('normalized',blue,'保留血管'),('repaired',teal,'去除血管')]:
    t=residuals[(residuals.group=='normal_val')&(residuals.method==name)].groupby('components').mae.mean()
    axes[1].plot(t.index,t,'.-',color=col,label=lab)
axes[1].set(xlabel='PCA 分量数',ylabel='正常验证 MAE／灰度级');axes[1].legend(fontsize=8)
finish(fig,'independent_summary')
