"""Build the LaTeX result tables of the report from the exported experiment data.

The report text itself (report/sections/body.tex) is written by hand.
"""
from pathlib import Path
import csv
import json

CODE=Path(__file__).resolve().parent
REPORT=CODE.parent/'report' if (CODE.parent/'report').is_dir() else CODE/'output'
DATA=CODE/'data'
NAMES={'girl':'Lena','baboon':'狒狒','goldhill':'Goldhill','characters':'印刷文字',
       'nerve':'神经细胞','tissue':'神经组织','leg':'腿部 CT','head':'头部 CT',
       'fingerprint':'指纹','handwriting':'手写文字','rice':'米粒'}


def read_csv(name):
    return list(csv.DictReader((DATA/name).open(encoding='utf-8-sig')))


def table(name,header,rows,align):
    lines=[r'\begin{tabular}{'+align+'}',r'\toprule', ' & '.join(header)+r' \\',r'\midrule']
    for row in rows:lines.append(' & '.join(map(str,row))+r' \\')
    lines.extend([r'\bottomrule',r'\end{tabular}'])
    (REPORT/'tables'/(name+'.tex')).write_text('\n'.join(lines)+'\n',encoding='utf8')


def number(x):return f'{float(x):.2f}'


def main():
    (REPORT/'tables').mkdir(exist_ok=True)
    summary=json.loads((DATA/'summary.json').read_text(encoding='utf8'))
    rows=summary['images'];ablation=read_csv('ablation.csv');sweep=read_csv('sensitivity.csv')
    cluster_sweep=read_csv('ct_gradient_sweep.csv')
    cluster_compare=read_csv('ct_cluster_comparison.csv')
    manifest=json.loads((CODE/'evidence/manifest.json').read_text(encoding='utf8'))
    table('paper_results',['图像','论文 O/K/B','本次 O/K/B','差值 $t_B-t_{pub}$','同图改阈值变化'],
          [[NAMES[x['name']],f"{x['paper_otsu']}/{x['paper_kapur']}/{x['paper_boundary']}",
            f"{x['otsu']}/{x['kapur']}/{x['boundary_mean']:.2f}",f"{x['delta_boundary']:+.2f}",
            f"{100*x['mask_change_at_paper_t']:.2f}\\%"] for x in rows[:6]],'lrrrr')
    table('native_results',['图像','尺寸','Otsu','Kapur','边界均值','主峰','样本数'],
          [[NAMES[x['name']],rf"{x['width']}\,$\times$\,{x['height']}",x['otsu'],x['kapur'],
            number(x['boundary_mean']),int(x['boundary_peak']),x['sample_count']]
           for x in rows if x['id'].startswith('native_')],'lrrrrrr')
    table('canvas_vs_paper',['对应场景','Canvas 实测 O/K/B','原文报告 O/K/B','边界阈值差'],
          [[NAMES[x['name']],f"{x['otsu']}/{x['kapur']}/{x['boundary_mean']:.2f}",
            f"{x['paper_otsu']}/{x['paper_kapur']}/{x['paper_boundary']}",
            f"{x['delta_boundary']:+.2f}"]
           for x in rows if x['id'] in ('native_girl','native_baboon')],'lrrr')
    table('ct_results',['来源与图像','$T$','$t_1$','$t_2$','$t_3$','样本数'],
          [[('论文图版 ' if r['id'].startswith('paper') else '课程原图 ')+NAMES[r['id'].split('_')[1]],
            r['T'],number(r['t1']),number(r['t2']),number(r['t3']) if r['t3'] else '--',r['samples']]
           for r in cluster_sweep if r['T'] in ['40','100']],'lrrrrr')
    def thresholds(value):
        return '/'.join(number(x) for x in value.split(';'))
    table('ct_cluster_comparison',['图像来源','峰谷法阈值','K-means 阈值','分区变化','最高类变化'],
          [[('图版 ' if x['id'].startswith('paper') else '课程 ') + NAMES[x['id'].split('_')[1]],
            thresholds(x['peak_valley']),thresholds(x['kmeans']),
            f'{float(x["label_change"]):.2%}'.replace('%',r'\%'),
            f'{float(x["high_class_change"]):.2%}'.replace('%',r'\%')]
           for x in cluster_compare],'lrrrr')
    table('sensitivity',['图像','最小 $t$','最大 $t$','极差','最大变化比例'],
          [[('P-' if x['id'].startswith('paper') else 'N-')+NAMES[x['id'].split('_')[1]],
            number(x['min_t']),number(x['max_t']),number(x['range_t']),f"{100*x['max_changed']:.2f}\\%"]
           for x in summary['sensitivity']],'lrrrr')
    exact=[]
    for key,Ts,pub in [('paper_girl',[40,100,160],[90,87,92]),('paper_baboon',[40,100,200],[129,124,122])]:
        for T,p in zip(Ts,pub):
            r=next(x for x in sweep if x['id']==key and x['T']==str(T))
            exact.append([NAMES[key.split('_')[1]],T,p,number(r['mean']),r['n_samples'],f"{float(r['changed_vs_T40'])*100:.2f}\\%"])
    table('paper_T_choices',['图像','$T$','论文 $t$','本次 $t$','边界样本数','相对 $T=40$ 变化'],exact,'lrrrrr')
    method_names={'combined_interpolated':'联合条件＋插值','combined_endpoints':'联合条件的像素端点',
                  'gradient_pixels':'仅梯度像素','zero_crossing_endpoints':'仅零交叉像素端点',
                  'zero_crossing_interpolated':'仅零交叉＋插值'}
    table('ablation',['图像','边界估计方式','$t$','相对联合法差值','掩膜变化'],
          [[NAMES[x['id'].split('_')[1]],method_names[x['method']],number(x['threshold']),
            f"{float(x['delta_vs_combined']):+.2f}",f"{float(x['changed_pixels'])*100:.2f}\\%"]
           for x in ablation if x['id'] in ['paper_nerve','paper_tissue','native_handwriting']],'llrrr')
    table('noise',[r'噪声 $\sigma_n$','$T$','阈值均值','阈值标准差','合成真值 IoU'],
          [[x['sigma'],x['T'],number(x['mean_t']),number(x['std_t']),f"{x['mean_iou']:.4f}"] for x in summary['noise']],'rrrrr')
    noise_panel_rows=read_csv('paper_noise.csv')
    table('paper_noise',['图 24 分图','原文 $t$','$T=40$','$T=100$','$T=200$','同图变化比例'],
          [[f'({x["panel"]})',x['paper_t'],
            *[number(y['mean']) for y in noise_panel_rows if y['panel']==x['panel']],
            f'{100*float(x["changed_vs_paper"]):.2f}'+r'\%']
           for x in noise_panel_rows if x['T']=='40'],'lrrrrr')
    matched=[x for x in read_csv('paired_controls.csv') if x['control']=='midpoint_same_edges']
    table('paired',['图像','共同边数','零点插值','中点取样','中点减零点','掩膜变化'],
          [[NAMES[x['id'].split('_')[1]],x['samples'],number(x['full']),number(x['threshold']),
            f'{float(x["delta"]):+.2f}',f'{100*float(x["change"]):.2f}'+r'\%']
           for x in matched if x['id'] in ['paper_girl','paper_nerve','paper_tissue','native_handwriting']],'lrrrrr')
    table('inputs',['编号','图像','来源','尺寸'],
          [[f"P{i+1}" if i<8 else f"N{i-7}",NAMES[x['name']],
            ('论文内嵌图版' if i<8 else 'Canvas 同内容：'+x['canvas_filename']),rf"{x['size'][0]}\,$\times$\,{x['size'][1]}"]
           for i,x in enumerate(manifest)],'llll')
    print('Report tables rebuilt.')


if __name__=='__main__':main()
