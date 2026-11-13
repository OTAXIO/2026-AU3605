"""Build Chinese LaTeX report and tables from the exported experiment data."""
from pathlib import Path
import csv
import json

CODE=Path(__file__).resolve().parent
REPORT=CODE.parent/'report'
DATA=CODE/'data'
NAMES={'girl':'Lena','baboon':'狒狒','goldhill':'Goldhill','characters':'印刷文字',
       'nerve':'神经细胞','tissue':'神经组织','leg':'腿部 CT','head':'头部 CT',
       'fingerprint':'指纹','disks':'圆片','handwriting':'手写文字','rice':'米粒'}


def read_csv(name):
    return list(csv.DictReader((DATA/name).open(encoding='utf-8-sig')))


def table(name,header,rows,align):
    lines=[r'\begin{tabular}{'+align+'}',r'\toprule', ' & '.join(header)+r' \\',r'\midrule']
    for row in rows:lines.append(' & '.join(map(str,row))+r' \\')
    lines.extend([r'\bottomrule',r'\end{tabular}'])
    (REPORT/'tables'/(name+'.tex')).write_text('\n'.join(lines)+'\n',encoding='utf8')


def number(x):return f'{float(x):.2f}'


def main():
    for p in ['tables','sections']:(REPORT/p).mkdir(exist_ok=True)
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
           for x in rows if x['id'].startswith('native_') and x['id']!='native_disks'],'lrrrrrr')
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
            ('论文内嵌图版' if i<8 else ('本地补充' if x['name']=='disks' else
              'Canvas 同内容：'+x['canvas_filename'])),rf"{x['size'][0]}\,$\times$\,{x['size'][1]}"]
           for i,x in enumerate(manifest)],'llll')
    evidence=CODE.parent/'evidence'/'repeatability.json'
    repeat=json.loads(evidence.read_text(encoding='utf8')) if evidence.exists() else {}
    verified=(f'同一环境完整重跑后，{len(repeat["csv"])} 张结果表的文件哈希均一致。'
              if repeat.get('all_equal') else '')
    max_matched=max(matched,key=lambda x:abs(float(x['delta'])))
    max_mask=max(matched,key=lambda x:float(x['change']))
    body=BODY.replace('@@REPEAT@@',verified).replace(
        '@@PAIRED@@', f'全部 {len(rows)} 幅图中，同边中点相对零点的最大阈值绝对偏移为 '
        f'{abs(float(max_matched["delta"])):.2f} 个灰度级，最大掩膜变化比例为 '
        f'{100*float(max_mask["change"]):.2f}'+r'\%。')
    body=body.replace('@@LOCAL_EXTRA@@',
        r'\paragraph{本地补充图。} 本地包另有圆片图 \texttt{40.gif}，不在 Canvas 发布包内。其结果单列，只用于观察非均匀背景下的二值分割。'+'\n'
        +r'\img[0.85\linewidth]{seg_native_disks}{本地补充圆片图；不计入七幅 Canvas 图。}'
        if any(x['id']=='native_disks' for x in rows) else '')
    cases=[]
    observations={
        'girl':'人物面部、帽檐和背景形成不同强度的边界。边界均值比 Otsu 低，因而白色区域略有扩大。主峰落在 67，与均值相差较大，说明纹理图像的全部边界灰度并未形成理想的单一窄峰。',
        'baboon':'毛发提供大量纹理边界。本次边界均值与 Otsu 接近，主峰也在邻近灰度范围；Kapur 的结果与原文差异较大。独立遍历计算已核对熵目标函数，当前材料仍不足以确定差异来自哪项原文实现细节。',
        'goldhill':'建筑、道路和远处景物具有不同对比度。边界均值低于 Otsu，低灰度的建筑细节更容易进入白色区域；它同时也会改变阴影区域的类别。这里的“保留更多细节”并不等价于分割精度更高。',
        'characters':'本次印刷文字图版的 Otsu 阈值也与原文有明显差距，提示输入版本无法完全对齐。均值 160.23 与主峰 120 相距较远，但不同阈值下文字形状变化有限，原因是文字与纸张之间的灰度谷较宽。',
        'nerve':'边界均值比 Otsu 和 Kapur 低，能保留较多较暗的末梢。主峰 36 又比均值更低，出现更多细小响应。原文图 15 用黑色显示细胞，本报告统一用白色表示高于阈值的一类；比较形状时需要考虑这一显示反色。',
        'tissue':'组织图的背景占比大，整体直方图集中在较高灰度。边界均值 196.30 接近原文 194，主峰 193 也接近，但均值并不自动排除所有背景纹理。该图的灰度分布密集，几个灰度级的变化仍可能影响可见的小结构。',
    }
    for name in ['girl','baboon','goldhill','characters','nerve','tissue']:
        main_width=r'0.86\linewidth' if name=='tissue' else r'\linewidth'
        reference_width=r'0.65\linewidth' if name=='tissue' else r'0.88\linewidth'
        cases.append(r'\clearpage\subsection{'+NAMES[name]+r'的二值分割对比}'+'\n'+
                     observations[name]+'\n'+
                     r'\img['+main_width+r']{seg_paper_'+name+r'}{上排为本次输入、全图灰度直方图、$T=40$ 的边界灰度直方图；下排依次为 Otsu、Kapur 和边界均值分割。主峰仅在直方图中标出。}'+'\n'+
                     r'\img['+reference_width+r']{published_'+name+r'}{原文对应结果图版\cite{wang}，左至右为 Otsu、Kapur 和论文方法。仅用于目视参照，未作为算法输入或真值。}'+'\n')
    body=body.replace('@@CASES@@','\n'.join(cases))
    (REPORT/'sections'/'body.tex').write_text(body,encoding='utf8')
    print('Report source and data tables rebuilt.')


BODY=r'''
\noindent\textbf{实验概况。} 本实验复现 Wang 与 Bai（2003）的边界灰度阈值选择方法\cite{wang}。以 Canvas 发布的七幅实验图为主，比较二值及 CT 多阈值分割。论文内嵌图版另作原文对照；以相同网格边上的零点与中点取样隔离插值作用，并用图 24 图版及有真值的合成图考察噪声影响。

\noindent\textbf{主要结果。} 固定 $T=40$ 时，Canvas 的 Lena 和狒狒边界均值阈值为 109.58、124.22，分别比原文报告高 19.58、2.22 个灰度级。头部 CT 得到两个阈值，腿部 CT 得到三个阈值，两幅图的最高灰度区均可辨认出骨结构。在 $T\in[40,200]$ 内，课程指纹的阈值极差为 1.74，补充实验中的论文神经细胞图版达到 51.78，说明门限稳定性与图像及保留的边界有关。

\tableofcontents
\clearpage
\section{实验任务与材料}
课程要求包括复现论文算法、运行分割并对照原文结果、评述可重复性与不同梯度门限下的阈值和分割变化，以及讨论能否仅依靠梯度或零交叉估计边缘灰度均值。11 月 4 日的课堂补充说明要求以发放的图像开展实验，再和论文结果对照。

\subsection{图像来源与比较边界}
Canvas 附件《课程大作业一实验图像PRLetter.zip》包含 Lena、狒狒、指纹、头部 CT、腿部 CT、手写文字和米粒七幅图。对 Canvas 附件逐文件计算 SHA-256，七幅图与本次输入一一匹配；本地文件名虽不同，内容相同。Lena、狒狒及两幅 CT 与论文场景对应，但并非相同数字图像。为对照原文，另从 PDF 内嵌图像提取图 5、6、18、21 的八幅图版；Goldhill、印刷文字、神经细胞和神经组织在 Canvas 包中没有独立原图。论文图版结果不计入 Canvas 图像实验。

这里的“论文图版”仍经过论文制作时的缩放或 JPEG 编码，不能等同于作者处理时的原始数据。提取时不重新截屏、不调整对比度、不缩放。图 5 中三幅图、图 6 中三幅图的裁剪坐标及来源页码记录在 \texttt{code/evidence/manifest.json}，源 PDF 和每个输入均保存 SHA-256。原文二值结果只放在参照目录，不进入阈值计算。

\begin{table}[H]\centering\small
\caption{分割实验输入清单。P 为论文图版；N 为本地输入，其中七幅与 Canvas 附件内容一致。}\input{tables/inputs.tex}
\end{table}

\subsection{统一处理与评价}
彩色图先解码为 RGB，再按 Pillow 的灰度转换规则 $Y=\operatorname{round}(0.299R+0.587G+0.114B)$ 转换为 8 位灰度；GIF 先展开调色板。算法内部使用 $[0,255]$ 的 float64，全部图像保留原尺寸。统一二值掩膜为
\begin{equation} B_t(x,y)=\mathbf{1}[I(x,y)>t]. \end{equation}
白色代表高于阈值的灰度类别；对黑色文字等暗目标，目标本身位于互补类别。显示反色不会改变阈值的含义。

课程自然图和 CT 未提供标注，因此不报告它们的 Dice、IoU 或分割准确率。使用阈值差、采样点数、白色比例及两个掩膜的变化比例
\begin{equation}
D(t_a,t_b)=\frac{1}{HW}\sum_{x,y}\mathbf{1}[B_{t_a}(x,y)\ne B_{t_b}(x,y)]
\end{equation}
描述变化。把原文阈值应用于本次输入后计算的 $D$ 只说明“同图更改阈值”的影响，不是对原文二值图的逐像素相似度。只有人为构造且具有解析真值的噪声实验计算 IoU。

\section{算法原理及可执行实现}
\noindent 本节先区分算法操作的对象，再给出离散计算规则。算法输入是单幅灰度图，输出是用于二值分割的一个灰度阈值，或用于多类别分割的一组阈值。表中各符号在正文与代码说明中保持一致。
\begin{table}[H]\centering\small
\caption{术语与符号约定。}
\begin{tabular}{lll}\toprule
术语 & 符号 & 含义\\\midrule
梯度门限 & $T$ & 对 Prewitt 幅值的筛选条件\\
灰度阈值 & $t$ & 图像二值化或灰度区间划分的阈值\\
边界采样点 & $p_b$ & 网格边上插值得到的 Laplacian 零点\\
边界插值灰度 & $b$ & $p_b$ 处的灰度估计\\
边界均值 & $\hat r$ & 本组边界插值灰度的算术平均\\
掩膜变化比例 & $D$ & 两个分割掩膜之间的差异比例\\\bottomrule
\end{tabular}\end{table}

\subsection{边界灰度均值的最优性}
令 $f(x,y)$ 表示连续灰度图像，$C$ 为一条有限长度 $L_C>0$ 的目标边界。论文把边界描述为
\begin{equation}
C=\{(x,y):\Delta f(x,y)=0,\ \|\nabla f(x,y)\|\ge T\}.
\end{equation}
阈值应逼近边界上的灰度，故定义平方误差目标
\begin{equation}
F(r)=\int_C(f-r)^2\,\mathrm{d}s.
\end{equation}
假设边界固定且 $f$ 在 $C$ 上可积，对 $r$ 求导可得
\begin{align}
F'(r)&=2L_Cr-2\int_C f\,\mathrm{d}s,\\
F''(r)&=2L_C>0.
\end{align}
因此唯一最小值为
\begin{equation}\label{eq:mean}
r^*=\frac{\int_C f\,\mathrm{d}s}{\int_C\mathrm{d}s}.
\end{equation}
均值的最优性针对固定边界上的平方拟合误差，\textbf{不直接证明}它使真实分割错误率最小。曲率、纹理和多个目标边界混合都会影响边界灰度分布。

离散实现用插值采样的均值 $\hat r=N^{-1}\sum_{i=1}^{N}b_i$ 估计式\eqref{eq:mean}。网格交点一般不严格等弧长，且梯度筛选也会改变采样分布；因此它是明确的离散近似，而非无条件的精确积分公式。理论上可用弧长权重 $w_i$ 改为 $\sum_iw_ib_i/\sum_iw_i$，本实验保留论文所述算术均值。

\subsection{为什么不能直接把边缘像素当作连续边界}
像素网格上的边缘响应通常覆盖边界两侧：一部分像素来自目标，一部分来自背景。它们的灰度可能形成双峰；边界点则位于这两类像素之间。论文第 3 节利用 Laplacian 零交叉的位置，在一条网格边的两个端点之间插值。

设相邻像素端点为 $p_1,p_2$，对应灰度、梯度幅值和 Laplacian 分别为 $f_1,f_2$、$g_1,g_2$、$l_1,l_2$。网格边必须同时满足
\begin{equation}\label{eq:gate}
l_1l_2<0,\qquad g_1+g_2\ge2T.
\end{equation}
注意第二项限制的是\textbf{端点梯度的平均值}，不要求两个端点各自都大于 $T$。在线性 Laplacian 近似下，零点位置和边界灰度为
\begin{equation}\label{eq:interp}
\alpha=\frac{-l_1}{l_2-l_1},\quad
p_b=(1-\alpha)p_1+\alpha p_2,\quad
b=(1-\alpha)f_1+\alpha f_2.
\end{equation}
异号保证 $0<\alpha<1$，故 $b$ 位于 $f_1,f_2$ 之间。例如 $f_1=20,f_2=220,l_1=-2,l_2=6$ 时，$\alpha=0.25$，$b=70$；端点均值却为 120。这个局部例子说明端点平均与插值边界平均在定义上不同。

\subsection{梯度、Laplacian 与边界单元}
原文第 5.2 节说明敏感性图采用 Prewitt，但未完整给出所有实验的卷积归一化和边界延拓。为使实现可复核，本实验固定
\begin{equation}
K_x=\begin{bmatrix}-1&0&1\\-1&0&1\\-1&0&1\end{bmatrix},\quad
K_y=K_x^{\mathsf T},\quad
K_L=\begin{bmatrix}1&1&1\\1&-8&1\\1&1&1\end{bmatrix}.
\end{equation}
采用相关计算 $g=\sqrt{(K_x\star I)^2+(K_y\star I)^2}$、$l=K_L\star I$。梯度核\textbf{不除以 3 或 6}，因此 $T$ 的单位是该核的响应值，不能当成灰度阈值。若核缩小 $c$ 倍，需要把 $T$ 同步缩小 $c$ 倍。

每个 $2\times2$ 网格单元有四条边。至少两条边通过式\eqref{eq:gate}时保留该单元；仅在属于合格单元的网格边上插值。共享边只统计一次；不连接零线、不要求闭合、不做 Canny 非极大抑制。卷积采用 mirror 延拓，最外圈导数不参与采样，以降低人为边界影响。严格使用 $l_1l_2<0$，端点恰为零时默认不算交叉；将其改为含零判据另做实现敏感性实验。

\begin{enumerate}
\item 读入灰度图，计算浮点 Prewitt 幅值和八邻域 Laplacian。
\item 分别遍历水平、垂直网格边，检查零交叉及平均梯度门限。
\item 标出至少有两条合格边的单元，去除孤立的单条候选边。
\item 对保留的唯一网格边用式\eqref{eq:interp}计算位置和边界灰度。
\item 对单一边界类别计算均值；对噪声或多个边界类别，考察主峰或分簇均值。
\item 用计算得到的实数阈值分割原始灰度图；空样本集合显式报告未定义，不替换为默认值。
\end{enumerate}
该过程的导数计算与网格遍历均为 $O(HW)$。256 个灰度直方图桶的处理代价相对很小。

\subsection{主峰与多阈值的具体化}
原文第 4.1 节在较强噪声或次要目标存在时建议选择主峰，第 4.2 节建议辨认不同边界灰度簇后计算簇均值，但未规定唯一聚类器、簇数选择准则或平滑参数。因此本实验把这些选择独立记录：边界灰度以整数为桶中心构成 256 桶直方图，Gaussian 一维平滑的标准差为 2 个灰度级；主峰是平滑后最高桶的位置。

多阈值时，依据论文实验的场景结构给定边界类别数：腿部 CT 为 3，头部 CT 为 2。检测间隔至少 25 个灰度级、突出度至少为最高桶 0.5\% 的局部峰，保留突出度最大的 $k$ 个；在相邻峰间的最低谷分簇，然后计算每簇原始边界灰度的均值。\textbf{类别数是实验先验，未从图像自动学习。} 本实现是对论文未具体规定部分的一种可执行补全，不能称为作者原始聚类程序。

\section{实验设置与对照方法}
主实验不预平滑，统一梯度门限为 $T=40$；该固定设置便于跨图比较，不代表每幅图的最佳门限。独立保存 $T=0,10,20,40,60,80,100,120,140,160,180,200,240,300,400,600$ 的扫描结果。对照包括 Otsu 最大类间方差和 Kapur 最大熵阈值法\cite{otsu,kapur}，两者均从全图直方图选二值阈值。

对于 $p_i$、$\omega_0(t)=\sum_{i\le t}p_i$、$\omega_1=1-\omega_0$，Otsu 最大化 $\omega_0\omega_1(\mu_0-\mu_1)^2$。Kapur 最大化
\begin{equation}
H_0(t)+H_1(t)=-\sum_{i\le t}\frac{p_i}{\omega_0}\log\frac{p_i}{\omega_0}
-\sum_{i>t}\frac{p_i}{\omega_1}\log\frac{p_i}{\omega_1}.
\end{equation}
忽略空类别；出现并列最大值时取最小阈值。基线与原文阈值的对照可以提示输入及实现差异，但不利用原文数值反向拟合参数。

\clearpage
\section{Canvas 图像的主实验}
\begin{table}[H]\centering\small
\caption{七幅 Canvas 实验图在固定 $T=40$ 下的二值结果。}\input{tables/native_results.tex}
\end{table}
\img[0.87\linewidth]{native_overview_1}{Canvas 中的 Lena、狒狒、指纹和头部 CT；每行依次为原图、Otsu、Kapur、边界均值分割。}
\clearpage
\img[0.94\linewidth]{native_overview_2}{Canvas 中的腿部 CT、手写文字和米粒；列顺序同上。}
\begin{table}[H]\centering\small
\caption{Canvas 图像与原文对应场景的阈值比较；O/K/B 分别为 Otsu、Kapur 和边界均值。}
\input{tables/canvas_vs_paper.tex}
\end{table}
Lena、狒狒可和原文图 11、12 比较，但不能假设输入像素一致。课程手写字不是原文的印刷文字；米粒和指纹也不硬配原文阈值。头、腿部 CT 分别与原文图 23、20 作结构对照，两幅 CT 的二值结果只作统一基线。

\clearpage
\section{CT 多阈值实验}
\subsection{课程原图的多类别分割}
多阈值 $t_1<t_2<\cdots<t_k$ 把灰度分成 $k+1$ 个区间，分别显示每个区间的掩膜。表中列出固定 $T=40$ 及 $T=100$ 的结果；原文图 20、23 没有列出对应的多阈值数值，因此这里主要比较结构形态和对梯度门限的依赖，不能给出“原文阈值误差”。

\begin{table}[H]\centering\small
\caption{CT 边界簇均值，空缺表示该图只需两个阈值。}\input{tables/ct_results.tex}
\end{table}
课程腿部 CT 在 $T=40$ 下得到 $23.24,74.07,174.69$，最高灰度类别目视主要对应骨环；中间两类体现不同软组织的灰度差异。类别只是强度区间，不能把每个像素都当成已验证的解剖学标签。课程头部 CT 得到 $84.32,190.64$，骨的高灰度区与背景、较低灰度组织可区分，但仍有部分灰度相近结构混合。

\img{ct_classes_native_leg}{课程腿部 CT，$T=40$，四列依次为由低到高的四个灰度类别；白色表示当前类别。}
\img{ct_classes_native_head}{课程头部 CT，$T=40$，三列依次为由低到高的三个灰度类别。}

\clearpage
\subsection{论文图版与梯度门限的影响}
论文腿部图版在 $T=40$ 下，边界样本中存在大量内部纹理，最高的三个突出峰被中间灰度主导；最高类别仍包含大量软组织，与原文骨环结果不一致。论文头部图版也把极亮区域形成的小峰选为第二簇，造成阈值偏高。这个失败结果保留在数据和图中，不能用“已经出现若干峰”来代替结构验证。

提高到 $T=100$ 后，论文腿部图版的三个阈值变为 $88.42,167.28,211.80$，论文头部图版的两个阈值变为 $92.96,183.71$。较强门限抑制部分内部纹理，结构分离有所改善。课程原图与论文图版的绝对灰度差异较大，不能直接共用一组数值阈值；同一幅图的边界簇也可能随 $T$ 改变。

\img{ct_classes_paper_leg}{论文腿部图版的 $T=40$ 结果，最高类别仍混入大量内部纹理。}
\img{ct_classes_paper_leg_T100}{相同腿部图版，$T=100$ 的结果。门限变化会改变哪些结构贡献边界样本。}
\img{ct_classes_paper_head_T100}{论文头部图版，$T=100$ 的结果。}

\clearpage
\subsection{与原文结构图版对照}
图中保留原文图 20 和 23 的完整掩膜图版。原文没有逐像素标注或多阈值数值，且部分掩膜的黑白显示方向与本报告不同，因此这里只比较结构与区间分离现象。课程原图的骨环及主要软组织区间得到分离；论文图版在 $T=40$ 下的内部碎片明显较多，$T=100$ 可以改善，但各灰度区间与原文仍未完全一致。\textbf{这些结果属于部分复现，不构成对原文全部 CT 分割的精确重现。}
\img{published_ct}{原文图 20（上，腿部 CT）和图 23（下，头部 CT），仅用于结构形态参照。图中原有字母标签保持原样。}

\clearpage
\subsection{固定边界样本的分簇方法对照}
受往届同课程 CT 聚类做法启发\cite{peer}，为区分梯度筛选与聚类规则的影响，将四幅 CT 在 $T=40$ 下已接受的边界灰度原样输入一维 K-means。两种方法使用相同的样本、簇数和原图。K-means 从峰谷法中心、分位数及等间距三个确定的初值出发，选择按最近中心计算的平方误差最小的一组中心，并以排序后的中心作分割阈值；主实验仍使用峰谷法。

\begin{table}[H]\centering\small
\caption{固定样本的 CT 分簇对照。分区变化和最高类变化均以整图像素数为分母。}
\input{tables/ct_cluster_comparison.tex}
\end{table}
同样本改用 K-means 后，论文腿部图版有 29.22\% 的像素改变类别，课程腿部图像仅有 1.12\%。由图可见，图版腿部的最高灰度类也随阈值改变。峰谷法依据局部峰谷分隔灰度簇，K-means 依据总体平方距离，较小的聚类误差并不意味着骨区更准。本次没有组织真值，故不据此对两法作准确率排序。
\img[0.93\linewidth]{ct_cluster_comparison}{四幅 CT 的全图和边界灰度直方图，以及两种分簇规则下最高灰度类的掩膜。红实线为峰谷法，绿虚线为 K-means。}
\clearpage
\section{梯度门限变化及稳定性}
\subsection{与原文同组门限的直接对照}
原文图 27 对 Lena 使用 $T=40,100,160$，报告阈值 90、87、92；图 28 对狒狒使用 $T=40,100,200$，报告 129、124、122。表中直接列出本次同组门限，不假定原文导数尺度必然与当前完全一致。

\begin{table}[H]\centering\small
\caption{复现论文图 27、28 的门限组。}\input{tables/paper_T_choices.tex}
\end{table}
Lena 在所选三个门限附近变化较小，而狒狒随着门限提高出现更明显的阈值下降。两者说明“边缘集合变化大而最终阈值可较稳定”能够在部分条件下出现，但并非所有输入和参数下都成立。

\img[0.91\linewidth]{sweep_paper_girl}{Lena：上行为保留的边界端点，中行为插值边界灰度直方图，下行为实际分割。}
\clearpage
\img[0.91\linewidth]{sweep_paper_baboon}{狒狒：按原文门限组比较边界集合、灰度分布和分割结果。}

\subsection{宽范围扫描}
表\ref{tab:sens}只统计 $40\le T\le200$ 中具有非空样本的运行。极差衡量阈值自身的漂移，最大变化比例与固定 $T=40$ 的掩膜比较。\textbf{样本数很少时仍可算出一个数值，但这个数值不保证有代表性。} 完整 CSV 保留更高门限的稀疏和空集合结果。

\begin{table}[H]\centering\small
\caption{梯度门限 $T\in[40,200]$ 的结果变化，P/N 的来源含义同前。}\label{tab:sens}\input{tables/sensitivity.tex}
\end{table}
课程指纹阈值极差仅 1.74，课程狒狒为 4.87；相对而言，论文神经细胞极差达到 51.78，课程腿部 CT 的单一全局均值极差达到 60.40。腿部 CT 本身包含多个边界类别，强门限会优先保留更强的边界，此时把所有边界混成一个均值尤其容易失去目标含义。这个单一均值扫描只是诊断，不能替代前节的多阈值分簇。

\img{sensitivity_paper}{论文图版的阈值、样本数、分割变化和主峰随梯度门限变化。曲线在空样本处中断。}
\clearpage
\img{sensitivity_native}{课程 Lena、狒狒、腿部 CT、头部 CT 的梯度门限扫描。}

门限过低时，大量噪声和纹理的零交叉进入统计；门限适当时，主要边界保留且干扰减少；门限过高时，弱边界先被排除，统计量偏向更强、更亮或不同结构。因而不能依据“某个 $T$ 最大”或“样本最多”选择最优门限。没有真值时，可结合边界直方图的主簇、采样覆盖、阈值平台与分割结构检查；这仍是稳定性诊断，不是有监督意义的最优参数证明。

\section{仅用梯度或零交叉是否可行}
\subsection{消融定义}
为了拆开“找点”和“估计灰度”的作用，比较五种定义：联合条件加插值；联合条件但直接平均其唯一像素端点；仅取 $g\ge40$ 的像素灰度均值；仅取零交叉所涉唯一端点的灰度均值；仅零交叉但仍做亚像素插值。后两项均保留边界单元检查，移除梯度门限。端点去重后每个像素统计一次；完整方法则每条唯一网格边统计一个插值点，所以权重方式也有所不同。

\begin{table}[H]\centering\footnotesize
\caption{部分图像的消融结果，变化比例均相对联合条件加插值。完整结果保存在 CSV。}
\resizebox{\linewidth}{!}{\input{tables/ablation.tex}}
\end{table}
神经细胞的完整方法阈值为 47.40，仅零交叉加插值降至 24.34；组织图则由 196.30 上升至 207.24，掩膜变化达到 42.24\%。这说明零交叉的噪声与纹理响应可以改变灰度统计，方向也取决于图像内容。

\img{ablation_paper_nerve}{神经细胞：五种边界灰度估计方式的分割结果。}
\img{ablation_paper_tissue}{组织图：仅用零交叉时背景灰度统计占比上升。}

\clearpage
\subsection{固定网格边的配对比较}
前述端点均值按去重像素计权，因此同时改变采样位置和权重。为单独检验位置，保留同一批通过联合条件的网格边，每条边分别取 Laplacian 零点和几何中点，各贡献一个灰度。对同一条边，插值灰度减中点灰度等于 $(\alpha-\tfrac12)(I_2-I_1)$；两端 Laplacian 绝对值相等时该差为零，其他情形不保证为零。不同边的差还可能互相抵消。

\begin{table}[H]\centering\small
\caption{固定 $T=40$、同一批网格边上的位置消融。掩膜变化以零点插值为参照。}
\input{tables/paired.tex}
\end{table}
@@PAIRED@@ 接近的全图均值不说明逐边灰度相同。与这一组不同，仅零交叉并插值保留了插值规则、移除了梯度门限，检验的是边集合改变。仅梯度基线仍按像素采样；补充结果限制它在与联合方法相同的图像内圈，排除了外圈像素造成的差异（\texttt{paired\_controls.csv}）。

\subsection{对课程问题的回答}
\textbf{只用梯度：} 可以构造一个边缘像素集合并计算其均值，但它估计的是“梯度条件下的像素灰度均值”。该集合仍可能包含边界两侧响应，且不提供 Laplacian 零线的位置。式\eqref{eq:interp}的局部例子已经说明，端点平均与连续边界灰度没有一般的相等保证。本实验中梯度均值在某些图上与联合方法接近，这表明它可以成为近似基线，不能据此把二者视为同一算法。

\textbf{只用零交叉：} 若仍对 Laplacian 异号端点插值，可以估计零线上的灰度，却失去排除弱纹理和噪声零线的依据；若直接平均零交叉端点，连采样位置也发生了变化。Laplacian 是二阶算子，对噪声敏感，因此单用它不能普遍替代论文的联合条件。

\textbf{二者配合的意义：} 梯度负责筛选有足够强度变化的候选位置，Laplacian 零交叉负责提供可插值的边界位置，二者各承担不同的约束。对理想、对称、充分采样的单一阶跃，梯度像素均值有可能恰好等于边界均值；这是特殊情形，不是可直接用于任意图像的结论。

\img{sampling_histograms}{Lena 的三种灰度统计。纹理图像中并不保证出现理想的一簇；此图也提醒不能从理论示意图反推实际分布。}

\clearpage
\section{噪声实验与适用条件}
\subsection{原文图 24 的图版重跑}
原文图 24--26 给出干净圆盘及三幅噪声图，报告阈值 126、127、124、128 \cite{wang}。将 PDF 第 13 页的内嵌图像分成四幅等尺寸图，裁去分隔和分图编号，不重采样。图版可能经过缩放及压缩，论文也未给出各图噪声方差、种子和完整门限，因此该实验只对发布图版做受控对照。三个门限均按前述设置运行，未按原文阈值择优。
\begin{table}[H]\centering\small
\caption{图 24 图版阈值。最后一列为同一图版采用 $T=40$ 的本次阈值和原文阈值时的掩膜变化比例。}
\input{tables/paper_noise.tex}
\end{table}
\img{paper_noise}{上：原文图 24(a)--(d) 的内嵌图版 \cite{wang}。下：本次在 $T=40$ 的阈值分割。图版对照不提供像素真值。}

图 24(d) 在 $T=40$ 时的阈值比原文低 27.67 个灰度级，但掩膜仅有 0.54\% 的像素不同。提高到 $T=200$ 后阈值差缩小至 6.57 个灰度级，采样边数也减少。这说明在该图版上，较严格的门限可缩小阈值偏差；较宽的灰度间隔则解释了低门限下为何仍能得到形状相近的圆盘。

\clearpage
\subsection{有真值的合成图对照}
图版无法控制实际噪声强度，另独立构造 $160\times180$ 的圆形二值图，中心 $(90,80)$、半径 45，背景 0、目标 255；加入标准差 $\sigma_n=0,10,20,40,60$ 的独立 Gaussian 噪声，裁剪到 $[0,255]$ 后四舍五入。固定随机种子为 2003，每组 20 次。相同噪声图在 $T=40,100,200$ 下重复处理，不预平滑。

\begin{table}[H]\centering\small
\caption{合成噪声实验，标准差为 20 次重复所得的样本标准差。}\input{tables/noise.tex}
\end{table}
无噪声时阈值为 126.14，略偏离理论中点 127.5，反映网格离散采样和曲线几何的影响；掩膜仍完全正确。$\sigma_n=40$ 时，$T=40$ 的阈值均值为 67.70、IoU 为 0.8627；$T=200$ 则为 124.96、IoU 为 0.9960。提高梯度门限在这幅高对比度合成图上可排除更多噪声边界。$\sigma_n=60$ 时，即使 $T=200$，IoU 也下降至 0.8637，表明鲁棒性有明显条件。

\img[0.90\linewidth]{noise_statistics}{合成噪声重复实验：阈值均值及标准差、分割 IoU。IoU 仅用于这幅具有已知真值的合成图。}

对于八邻域 Laplacian，独立同方差噪声通过核后方差为 $(8+64)\sigma_n^2=72\sigma_n^2$。这说明二阶算子会放大噪声；高梯度筛选可能改善信噪比，但不能保证强噪声被完全排除。原文也建议必要时采用非线性扩散，本次未把额外去噪混入主实验，而是把 Gaussian $\sigma_s=0.7,1$ 作为实现敏感性对照单独保存。

\clearpage
\section{实验报告评述}
\subsection{结果的可重复性}
@@REPEAT@@输入副本、裁剪坐标、灰度转换、算子、门限、峰检测规则和随机种子固定。边界位置与灰度保存在 NPZ，报告表格直接由结果构建。独立逐单元遍历、已知插值、对称与仿射性质及两个基线目标函数的穷举核对可检验局部计算一致性。

这种内部一致性没有解决与原文的全部对应关系。论文\cite{wang}没有完整公开每幅图的原始像素数据、所有门限、导数尺度、共享边权重及聚类实现，PDF 图版又经过制版。当前阈值差异可能由输入及实现约定共同造成，现有实验不能把它们唯一归因于某一因素。因此，保留失败案例是对复现范围的界定，也为后续在同一原图与作者参数上进行对照留下可检查的实现。

\subsection{不同梯度门限下的最优阈值与分割}
式\eqref{eq:mean}的最优性以\emph{固定边界}为前提。改变 $T$ 会改变边界集合 $C_T$，也就改变了需要最小化的目标 $F_T(r)$。每组样本的均值对本组平方误差都最优，却不表示这些均值必须彼此相近。

门限扫描和消融共同指向一个解释：统计结果取决于哪些边界被纳入，而不仅取决于是否使用均值。去掉梯度筛选时，背景纹理可进入零线集合；提高门限时，弱边界又可能先被移除。这与原文第 5.2 节对稳定性的条件性表述一致，但本次没有单独识别每条零线对应的真实物体，因而不能将所有漂移都归因于弱边界丢失。导数尺度和图像版本仍是并存的影响因素。

阈值稳定与掩膜稳定还应分别评价。对固定图像且 $t_a\le t_b$，只有 $t_a<I\le t_b$ 的像素会翻转，变化比例正好等于这段灰度的像素质量。宽灰度谷内的阈值即便相差较大，也可能只改动少量像素；密集灰度处则相反。因此门限选择应同时检查样本覆盖、灰度簇和掩膜变化。没有标注时，这仍不能确定分割错误率最小的门限。

\subsection{方法优点、局限与后续改进}
该方法提供了从连续边界灰度到离散阈值的可解释联系。相对于直接按全图像素计数，若目标的有效边界能够被提取，边界统计可减弱区域面积对权重的直接作用；本次组织图的零交叉消融也说明，背景纹理仍可能重新主导统计。因而面积不平衡方面的优势以边界筛选有效为前提。

多阈值 CT 进一步限定了这一前提。总体均值不能保留多个边界类别的含义，分簇后又会受到类别数、峰检测及门限的影响。本实验使用已知场景类别数和明确的峰谷规则，只验证这一可执行补全在所给图像上的行为，没有验证自动类别数估计或解剖学像素标注。

下一步首先应取得与原文一致的原始图像和逐图参数，以区分输入变化与实现约定的作用；在此基础上比较等权网格采样和弧长加权，才能检验方向性采样偏差对阈值的贡献。若要比较算法的分割优劣，还需要人工标注及预先确定的参数选择规则。这些数据缺口不影响当前的内部重跑一致性，却限制了对原文精确重现和总体分割性能的判断。

\clearpage
\appendix
\section{论文图版的补充逐图对照}
\begin{table}[H]\centering\small
\caption{六幅论文图版的二值阈值。O/K/B 分别指 Otsu、Kapur、边界均值。最后一列在同一幅输入上比较采用本次边界阈值和原文边界阈值时的像素变化比例。}
\resizebox{\linewidth}{!}{\input{tables/paper_results.tex}}
\end{table}
原文图 11--16 给出的边界阈值依次为 90、122、107、148、42、194。本次固定 $T=40$，边界均值和边界直方图主峰可能相差较大，因此在逐图结果中同时标出。

六幅图的边界阈值平均绝对差为 5.98。Lena、神经细胞及组织图取得相近的阈值范围。印刷文字的 Otsu 阈值也由原文 147 变为本次 126，说明差异还涉及图像版本或实现细节。狒狒图中 Kapur 阈值差异的具体来源尚未确定。

@@CASES@@
\clearpage
\section{文件与复现说明}
@@LOCAL_EXTRA@@
\begin{itemize}
\item \texttt{boundary.py}：导数、联合条件、边界单元、插值、均值、主峰、多阈值和两个基线。
\item \texttt{prepare\_inputs.py}：解压课程图像、从 PDF 提取原图图版、保存来源记录。
\item \texttt{run\_experiments.py}：全部实验、数据、掩膜和图表生成。
\item \texttt{test\_algorithms.py}：独立数值与几何检查，共 12 项测试方法，部分测试遍历多组条件。
\item \texttt{build\_report.py}：从实际结果生成本报告正文和表格。
\end{itemize}
测试覆盖实现一致性和已知数学性质，不证明自然图像的分割正确率，也不证明与作者未公开代码完全一致。\texttt{implementation\_sensitivity.csv} 另记录严格/含零交叉、是否要求边界单元、预平滑尺度这三项实现选择的影响。

\subsection{复现命令}
在 \texttt{work\_codex} 目录下执行：
\begin{lstlisting}
python -m pip install -r code/requirements.txt
python code/test_algorithms.py
python code/run_experiments.py
python code/build_report.py
\end{lstlisting}
正常重跑读取已交付的输入副本，先验证哈希，再重算全部实验和图表。若需要重新从提供的论文与压缩包提取输入，运行 \texttt{python code/run\_experiments.py --prepare}；当外层原材料不可用时，也可从项目内 \texttt{references} 的论文副本重建论文图版。图像解码、实验计算、绘图和报告构建均无需网络。

报告以 \texttt{report/main.tex} 为主文件，用 XeLaTeX 编译；配套图表已生成，编译不需要运行 Python 或启用 shell-escape。实验数值位于 \texttt{code/data}。


\begingroup\small
\begin{thebibliography}{9}
\bibitem{wang} Lisheng Wang, Jing Bai. Threshold selection by clustering gray levels of boundary. \textit{Pattern Recognition Letters}, 24 (2003): 1983--1999. DOI: \href{https://doi.org/10.1016/S0167-8655(03)00037-0}{10.1016/S0167-8655(03)00037-0}.
\bibitem{otsu} Nobuyuki Otsu. A threshold selection method from gray-level histograms. \textit{IEEE Transactions on Systems, Man, and Cybernetics}, 9(1), 1979: 62--66. DOI: \href{https://doi.org/10.1109/TSMC.1979.4310076}{10.1109/TSMC.1979.4310076}.
\bibitem{kapur} J. N. Kapur, P. K. Sahoo, A. K. C. Wong. A new method for gray-level picture thresholding using the entropy of the histogram. \textit{Computer Vision, Graphics, and Image Processing}, 29(3), 1985: 273--285. DOI: \href{https://doi.org/10.1016/0734-189X(85)90125-2}{10.1016/0734-189X(85)90125-2}.
\bibitem{peer} PasserbyZzz. AU3605 Project1，2025 秋季课程项目。仅参考 CT 分簇比较思路；本报告在本次输入上独立计算。\href{https://github.com/PasserbyZzz/AU3605/blob/a772ee3c11bf39330f9ddf0e66cef8b56f21b8b2/Project1/leg/leg.py}{公开实现（a772ee3）}。
\end{thebibliography}\endgroup
'''

if __name__=='__main__':main()
