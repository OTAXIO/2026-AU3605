"""Run all experiments, export CSV/NPZ/masks, and rebuild report figures.

From the project root: python code/run_experiments.py
No published result or threshold is used by any threshold-selection function.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import sys
import numpy as np
from PIL import Image, ImageOps
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from boundary import (derivatives, sample_from_fields, boundary_samples, otsu,
                      kapur, segment, histogram, dominant_peak, cluster_thresholds)

CODE=Path(__file__).resolve().parent
WORK=CODE.parent
DATA=CODE/'data'
FIG=(WORK/'report' if (WORK/'report').is_dir() else CODE/'output')/'figures'
T_BASE=40.
T_VALUES=[0,10,20,40,60,80,100,120,140,160,180,200,240,300,400,600]
PAPER_THRESHOLDS={
    'girl':(101,139,90),'baboon':(125,142,122),'goldhill':(113,133,107),
    'characters':(147,167,148),'nerve':(67,88,42),'tissue':(205,185,194)}
LABELS={'girl':'Lena / girl','baboon':'Baboon','goldhill':'Goldhill',
        'characters':'Characters','nerve':'Nerve cell','tissue':'Nervous tissue',
        'leg':'Leg CT','head':'Head CT','fingerprint':'Fingerprint',
        'handwriting':'Handwriting','rice':'Rice'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,
                     'axes.spines.top':False,'axes.spines.right':False,
                     'pdf.fonttype':42,'ps.fonttype':42,'savefig.dpi':220})


def write_csv(name,rows):
    if not rows:return
    with (DATA/name).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def savefig(fig,name):
    fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight',pad_inches=.04)
    fig.savefig(FIG/(name+'.png'),bbox_inches='tight',pad_inches=.04)
    plt.close(fig)


def panel(ax,image,title,gray=True):
    ax.imshow(image,cmap='gray' if gray else None,vmin=0,vmax=255 if gray else None,
              interpolation='nearest')
    ax.set_title(title,fontsize=9,pad=5)
    ax.set_xticks([]);ax.set_yticks([])
    for s in ax.spines.values():s.set_visible(False)


def load(item):
    im=Image.open(CODE/item['file'])
    if im.mode=='P':im=im.convert('RGB')
    return np.asarray(im.convert('L'),dtype=np.uint8)


def binary_u8(f,t):
    return segment(f,t).astype(np.uint8)*255


def six_panel(item,f,s,t_o,t_k,mean,peak):
    name=item['id'];label=LABELS[item['name']]
    fig,axs=plt.subplots(2,3,figsize=(9.3,6.0),layout='constrained')
    panel(axs[0,0],f,label+' / input')
    bins=np.arange(257)-.5
    for ax,v,title,marks in [(axs[0,1],f.ravel(),'Input gray-level histogram',
                               [(t_o,'Otsu','-'),(t_k,'Kapur','--')]),
                              (axs[0,2],s.values,'Boundary gray-level histogram',
                               [(mean,'Mean','-'),(peak,'Mode','--')])]:
        ax.hist(v,bins=bins,color='#537a9d')
        for (t,caption,style),color in zip(marks,['#ac442d','#20756e']):
            ax.axvline(t,color=color,ls=style,lw=1.25,label=f'{caption}: {t:.2f}')
        ax.legend(fontsize=8)
        ax.set(title=title,xlim=(0,255),xlabel='Gray level',ylabel='Count')
    panel(axs[1,0],binary_u8(f,t_o),f'Otsu: {t_o}')
    panel(axs[1,1],binary_u8(f,t_k),f'Kapur: {t_k}')
    panel(axs[1,2],binary_u8(f,mean),f'Boundary mean: {mean:.2f}')
    savefig(fig,'seg_'+name)


def main_experiments(manifest):
    rows=[];cluster_rows=[];ablation=[]
    results={}
    for item in manifest:
        key=item['id'];f=load(item);ff,g,l=derivatives(f)
        s=sample_from_fields(ff,g,l,T=T_BASE)
        if s.values.size==0:raise RuntimeError(f'No samples for {key} at base T.')
        mean=s.mean;peak=dominant_peak(s.values);to=otsu(f);tk=kapur(f)
        out=DATA/'masks'/key;out.mkdir(parents=True,exist_ok=True)
        Image.fromarray(f).save(out/'gray.png')
        for method,t in [('otsu',to),('kapur',tk),('boundary_mean',mean),('boundary_peak',peak)]:
            Image.fromarray(binary_u8(f,t)).save(out/(method+'.png'))
        np.savez_compressed(out/'boundary_samples.npz',values=s.values,xy=s.xy,
                            alpha=s.alpha,endpoint_values=s.endpoint_values)
        row=dict(id=key,name=item['name'],source=item['source'],width=f.shape[1],
                 height=f.shape[0],T=T_BASE,sample_count=len(s.values),
                 edge_cells=s.cell_count,otsu=to,kapur=tk,boundary_mean=mean,
                 boundary_peak=peak,white_fraction=float(np.mean(f>mean)))
        paper=PAPER_THRESHOLDS.get(item['name'])
        for j,m in enumerate(['otsu','kapur','boundary']):
            row['paper_'+m]=paper[j] if paper else ''
        if paper:
            row['delta_boundary']=mean-paper[2]
            row['mask_change_at_paper_t']=float(np.mean((f>mean)!=(f>paper[2])))
        else:
            row['delta_boundary']='';row['mask_change_at_paper_t']=''
        rows.append(row)
        results[key]=dict(item=item,f=f,g=g,l=l,s=s,row=row)
        six_panel(item,f,s,to,tk,mean,peak)
        if item['name'] in ('leg','head'):
            k=3 if item['name']=='leg' else 2
            ts,info=cluster_thresholds(s.values,k)
            label=np.digitize(f,ts,right=True)
            Image.fromarray((label*255/k).astype(np.uint8)).save(out/'multilevel.png')
            np.save(out/'multilevel_labels.npy',label)
            for j,t in enumerate(ts):
                cluster_rows.append(dict(id=key,boundary_class=j+1,k=k,threshold=t,
                                         peak=info['peaks'][j],count=info['counts'][j],
                                         valleys=';'.join(map(str,info['valleys']))))
            fig,axs=plt.subplots(2,k+1,figsize=(10,5.6),layout='constrained')
            panel(axs[0,0],f,LABELS[item['name']]+' / input')
            colors=['#111111','#8bb6d8','#e9a668','#f4f3d9']
            rgb=np.array([matplotlib.colors.to_rgb(c) for c in colors])[label]
            panel(axs[1,0],rgb,'Gray-level classes',gray=False)
            for j in range(k):
                ax=axs[0,j+1];ax.hist(s.values,bins=np.arange(257),color='#426e94')
                ax.axvline(ts[j],color='#c85939',lw=1.3)
                ax.set(xlim=(0,255),xlabel='Boundary gray level',ylabel='Count',
                       title=f'Cluster {j+1}: t={ts[j]:.2f}')
                panel(axs[1,j+1],(label==j)*255,f'Class {j}: intensity interval')
            # Last class has its own full-size mask; avoid hiding a required CT structure.
            savefig(fig,'ct_'+key)
            fig,axs=plt.subplots(1,k+1,figsize=(10,3),layout='constrained')
            for j in range(k+1):
                panel(axs[j],(label==j)*255,f'Class {j}')
                Image.fromarray(((label==j)*255).astype(np.uint8)).save(out/f'class_{j}.png')
            savefig(fig,'ct_classes_'+key)
        # Ablation distinguishes sampling location from gradient-based rejection.
        zero=sample_from_fields(ff,g,l,T=0,gradient_gate=False)
        grad_values=f[(g>=T_BASE)]
        variants={
            'combined_interpolated':(s.values,s.mean),
            'combined_endpoints':(f[s.pixel_mask],float(np.mean(f[s.pixel_mask]))),
            'gradient_pixels':(grad_values,float(np.mean(grad_values))),
            'zero_crossing_endpoints':(f[zero.pixel_mask],float(np.mean(f[zero.pixel_mask]))),
            'zero_crossing_interpolated':(zero.values,zero.mean),
        }
        for method,(vals,t) in variants.items():
            ablation.append(dict(id=key,method=method,count=len(vals),threshold=t,
                                 delta_vs_combined=t-mean,
                                 changed_pixels=float(np.mean((f>t)!=(f>mean)))))
    write_csv('main_results.csv',rows);write_csv('ct_thresholds.csv',cluster_rows)
    write_csv('ablation.csv',ablation)
    return results,rows,cluster_rows,ablation


def sensitivity(results):
    rows=[];detail=[]
    for key,d in results.items():
        f=d['f'];base=f>d['s'].mean
        for T in T_VALUES:
            s=sample_from_fields(f,d['g'],d['l'],T=T)
            mean=s.mean
            rows.append(dict(id=key,T=T,n_samples=len(s.values),edge_cells=s.cell_count,
                             mean=mean,peak=dominant_peak(s.values),
                             changed_vs_T40=float(np.mean((f>mean)!=base)) if len(s.values) else float('nan'),
                             white_fraction=float(np.mean(f>mean)) if len(s.values) else float('nan')))
        default=results[key]['s'].mean
        subset=[r for r in rows if r['id']==key and r['n_samples']>0 and 40<=r['T']<=200]
        detail.append(dict(id=key,min_t=min(x['mean'] for x in subset),
                           max_t=max(x['mean'] for x in subset),
                           range_t=max(x['mean'] for x in subset)-min(x['mean'] for x in subset),
                           max_changed=max(x['changed_vs_T40'] for x in subset)))
    write_csv('sensitivity.csv',rows);write_csv('sensitivity_summary.csv',detail)
    for group,keys in [('paper',['paper_girl','paper_baboon','paper_nerve','paper_tissue']),
                       ('native',['native_girl','native_baboon','native_leg','native_head'])]:
        fig,axs=plt.subplots(2,2,figsize=(9.0,6.1),layout='constrained')
        for key in keys:
            data=[r for r in rows if r['id']==key]
            xs=np.array([x['T'] for x in data]);ys=[x['mean'] for x in data]
            axs[0,0].plot(xs,ys,'o-',ms=3,label=key.replace(group+'_',''))
            axs[0,1].plot(xs,[x['n_samples'] for x in data],'o-',ms=3)
            axs[1,0].plot(xs,[100*x['changed_vs_T40'] for x in data],'o-',ms=3)
            axs[1,1].plot(xs,[x['peak'] for x in data],'o-',ms=3)
        for ax,title,y in zip(axs.flat,['Boundary mean','Boundary samples','Segmentation change','Main histogram peak'],
                             ['Threshold t','Number of samples','Pixels changed vs T=40 (%)','Threshold t']):
            ax.set(title=title,xlabel='Prewitt gradient gate T',ylabel=y);ax.grid(alpha=.2)
        axs[0,0].legend(fontsize=8)
        savefig(fig,'sensitivity_'+group)
    # Match exactly the T choices described in paper Figs. 27 and 28.
    for key,Ts in [('paper_girl',[40,100,160]),('paper_baboon',[40,100,200])]:
        f=results[key]['f'];g=results[key]['g'];l=results[key]['l']
        fig,axs=plt.subplots(3,3,figsize=(8.6,8.0),layout='constrained')
        for j,T in enumerate(Ts):
            s=sample_from_fields(f,g,l,T=T)
            panel(axs[0,j],s.pixel_mask*255,f'T={T}: {len(s.values)} samples')
            axs[1,j].hist(s.values,bins=np.arange(257),color='#426e94')
            axs[1,j].axvline(s.mean,color='#c85939')
            axs[1,j].set(xlim=(0,255),xlabel='Boundary gray level',ylabel='Count')
            panel(axs[2,j],binary_u8(f,s.mean),f'Computed t={s.mean:.2f}')
        savefig(fig,'sweep_'+key)
    return rows,detail


def ablation_figures(results,ablation):
    for key in ['paper_girl','paper_nerve','paper_tissue','native_handwriting']:
        d=results[key];f=d['f']
        rows=[x for x in ablation if x['id']==key]
        fig,axs=plt.subplots(1,5,figsize=(11,3.0),layout='constrained')
        titles=['Combined + interpolation','Combined endpoints','Gradient pixels',
                'Zero-crossing endpoints','Zero-crossing interpolation']
        for ax,row,title in zip(axs,rows,titles):
            panel(ax,binary_u8(f,row['threshold']),title+'\n'+f"t={row['threshold']:.2f}")
        savefig(fig,'ablation_'+key)
    key='paper_girl';d=results[key];s=d['s']
    fig,axs=plt.subplots(1,3,figsize=(9.0,2.8),layout='constrained')
    for ax,vals,title in zip(axs,[d['f'][d['g']>=T_BASE],s.endpoint_values.ravel(),s.values],
                             ['Gradient-selected pixel values','Endpoints of accepted grid edges','Interpolated boundary values']):
        ax.hist(vals,bins=np.arange(257),color='#426e94')
        ax.set(title=title,xlabel='Gray level',ylabel='Count',xlim=(0,255))
    savefig(fig,'sampling_histograms')


def noise_experiment():
    y,x=np.mgrid[:160,:180]
    truth=((x-90)**2+(y-80)**2<45**2)
    clean=truth.astype(float)*255
    rng=np.random.default_rng(2003)
    rows=[];examples=[]
    for sigma in [0,10,20,40,60]:
        for rep in range(20):
            f=np.rint(np.clip(clean+rng.normal(0,sigma,clean.shape),0,255)).astype(np.uint8)
            ff,g,l=derivatives(f)
            for T in [40,100,200]:
                s=sample_from_fields(ff,g,l,T=T)
                mask=f>s.mean
                iou=np.sum(mask&truth)/np.sum(mask|truth)
                rows.append(dict(sigma=sigma,repeat=rep,T=T,n_samples=len(s.values),
                                 threshold=s.mean,iou=float(iou)))
            if rep==0:examples.append(f)
    write_csv('noise_repeats.csv',rows)
    summary=[]
    for sigma in [0,10,20,40,60]:
        for T in [40,100,200]:
            rs=[r for r in rows if r['sigma']==sigma and r['T']==T]
            summary.append(dict(sigma=sigma,T=T,n_repeats=len(rs),
                                mean_t=float(np.mean([r['threshold'] for r in rs])),
                                std_t=float(np.std([r['threshold'] for r in rs],ddof=1)),
                                mean_iou=float(np.mean([r['iou'] for r in rs]))))
    write_csv('noise_summary.csv',summary)
    fig,axs=plt.subplots(1,2,figsize=(8.5,3.2),layout='constrained')
    for T in [40,100,200]:
        r=[x for x in summary if x['T']==T]
        axs[0].errorbar([x['sigma'] for x in r],[x['mean_t'] for x in r],
                        yerr=[x['std_t'] for x in r],marker='o',capsize=3,label=f'T={T}')
        axs[1].plot([x['sigma'] for x in r],[x['mean_iou'] for x in r],'o-',label=f'T={T}')
    axs[0].axhline(127.5,color='gray',ls='--',lw=1,label='Midpoint 127.5')
    axs[0].set(xlabel='Added Gaussian noise sigma',ylabel='Threshold: mean +/- SD',title='20 seeded repeats')
    axs[1].set(xlabel='Added Gaussian noise sigma',ylabel='IoU to synthetic truth',title='Synthetic accuracy only')
    for ax in axs:ax.legend(fontsize=8);ax.grid(alpha=.2)
    savefig(fig,'noise_statistics')
    fig,axs=plt.subplots(2,5,figsize=(10,4.4),layout='constrained')
    for j,(sigma,f) in enumerate(zip([0,10,20,40,60],examples)):
        s=boundary_samples(f,T=100)
        panel(axs[0,j],f,f'Noise sigma={sigma}')
        panel(axs[1,j],binary_u8(f,s.mean),f'T=100, t={s.mean:.2f}')
    savefig(fig,'noise_examples')
    return summary


def implementation_sensitivity(results):
    rows=[]
    for key in ['paper_girl','paper_baboon','paper_nerve','paper_tissue','native_leg','native_head']:
        f=results[key]['f']
        for sigma in [0,.7,1.]:
            for strict in [True,False]:
                for cell in [True,False]:
                    s=boundary_samples(f,T=40,sigma=sigma,strict=strict,require_cell=cell)
                    rows.append(dict(id=key,sigma=sigma,strict_sign_change=strict,
                                     require_edge_cell=cell,n_samples=len(s.values),threshold=s.mean))
    write_csv('implementation_sensitivity.csv',rows)


def ct_gate_comparison(results):
    """Expose clustering failures as well as successes across gradient gates."""
    rows=[]
    for key in ['paper_leg','paper_head','native_leg','native_head']:
        d=results[key];f=d['f'];k=3 if key.endswith('leg') else 2
        for T in T_VALUES:
            s=sample_from_fields(f,d['g'],d['l'],T=T)
            try:
                ts,info=cluster_thresholds(s.values,k)
                status='sparse' if len(s.values)<100 else 'computed'
                row=dict(id=key,T=T,samples=len(s.values),status=status,
                         t1=ts[0],t2=ts[1],t3=ts[2] if k==3 else '')
            except ValueError as exc:
                rows.append(dict(id=key,T=T,samples=len(s.values),status=str(exc),t1='',t2='',t3=''))
                continue
            rows.append(row)
            if T!=100:continue
            label=np.digitize(f,ts,right=True)
            fig,axs=plt.subplots(1,k+1,figsize=(10,3),layout='constrained')
            out=DATA/'masks'/key
            np.save(out/'multilevel_labels_T100.npy',label)
            for j in range(k+1):
                panel(axs[j],(label==j)*255,f'T=100 / class {j}')
                Image.fromarray(((label==j)*255).astype(np.uint8)).save(out/f'class_{j}_T100.png')
            savefig(fig,'ct_classes_'+key+'_T100')
    write_csv('ct_gradient_sweep.csv',rows)


def plot_published_panels(results):
    # The full published panels include their original (a)/(b)/(c) labels.
    for name in PAPER_THRESHOLDS:
        original=Image.open(CODE/'references'/'published_results'/(name+'.png')).convert('L')
        # Keep the entire result image without inferring any pixel-level labels.
        fig,ax=plt.subplots(figsize=(9,3.4),layout='constrained')
        panel(ax,original,'Published Otsu (a), Kapur (b), boundary method (c)')
        savefig(fig,'published_'+name)
    published_ct_figure()


def published_ct_figure():
    fig,axs=plt.subplots(2,1,figsize=(9,5.5),layout='constrained')
    for ax,name,fig_no in zip(axs,['leg','head'],[20,23]):
        original=Image.open(CODE/'references'/'published_results'/(name+'.png')).convert('L')
        panel(ax,original,f'Published Fig. {fig_no}: '+LABELS[name]+' structure masks')
    savefig(fig,'published_ct')


def native_overviews(results):
    keys=[k for k in results if k.startswith('native_')]
    for idx in range(2):
        selected=keys[idx*4:(idx+1)*4]
        fig,axs=plt.subplots(len(selected),4,figsize=(10.3,2.5*len(selected)),layout='constrained')
        for i,key in enumerate(selected):
            d=results[key];f=d['f'];r=d['row']
            panel(axs[i,0],f,LABELS[d['item']['name']]+' / input')
            for ax,method,title in zip(axs[i,1:],['otsu','kapur','boundary_mean'],['Otsu','Kapur','Boundary mean']):
                t=r[method];panel(ax,binary_u8(f,t),f'{title}: {t:.2f}')
        savefig(fig,f'native_overview_{idx+1}')


def run():
    from diagnostics import ct_cluster_comparison, paired_controls, paper_noise
    for p in [DATA,FIG,CODE/'evidence']:p.mkdir(parents=True,exist_ok=True)
    parser=argparse.ArgumentParser()
    parser.add_argument('--prepare',action='store_true',help='Re-extract inputs from supplied PDF/archive')
    args=parser.parse_args()
    manifest_path=CODE/'evidence'/'manifest.json'
    if args.prepare or not manifest_path.exists() or not (CODE/'evidence'/'paper_noise_manifest.json').exists():
        from prepare_inputs import prepare
        manifest=prepare()
    else:manifest=json.loads(manifest_path.read_text(encoding='utf8'))
    for m in manifest:
        actual=hashlib.sha256((CODE/m['file']).read_bytes()).hexdigest()
        if actual!=m['sha256']:raise RuntimeError('Input hash mismatch: '+m['id'])
    print('Inputs verified:',len(manifest),flush=True)
    results,rows,clusters,ablation=main_experiments(manifest)
    print('Main experiments finished.',flush=True)
    sweeps,summ=sensitivity(results)
    ablation_figures(results,ablation)
    noise=noise_experiment();implementation_sensitivity(results);ct_gate_comparison(results);plot_published_panels(results);native_overviews(results)
    write_csv('paired_controls.csv', paired_controls(results, T_BASE))
    ct_fig, ct_rows = ct_cluster_comparison(results, clusters, panel)
    write_csv('ct_cluster_comparison.csv', ct_rows)
    savefig(ct_fig, 'ct_cluster_comparison')
    fig24, noise_rows = paper_noise(CODE, panel)
    write_csv('paper_noise.csv', noise_rows)
    savefig(fig24, 'paper_noise')
    versions=dict(python=platform.python_version(),platform=platform.platform())
    for pkg in ['numpy','scipy','matplotlib','Pillow','pypdf']:
        versions[pkg]=importlib.metadata.version(pkg)
    (CODE/'evidence'/'versions.json').write_text(json.dumps(versions,indent=2),encoding='utf8')
    payload=dict(base_T=T_BASE,images=rows,ct_clusters=clusters,sensitivity=summ,noise=noise)
    (DATA/'summary.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    print('All experiments finished. Figures:',len(list(FIG.glob('*.pdf'))),flush=True)
    for row in rows:
        print(f"{row['id']:22s} mean={row['boundary_mean']:7.2f} peak={row['boundary_peak']:3.0f} Otsu={row['otsu']:3d} Kapur={row['kapur']:3d}")


if __name__=='__main__':run()
