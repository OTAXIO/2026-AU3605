"""Controlled experiments separating input, boundary support and interpolation."""
import hashlib
import json
import numpy as np
from PIL import Image
from matplotlib import pyplot as plt
from scipy.cluster.vq import ClusterError, kmeans2
from boundary import boundary_samples, dominant_peak, sample_from_fields


def ct_cluster_comparison(results, cluster_rows, draw_panel):
    """Change only the clustering rule, using the same accepted T=40 samples."""
    keys = ['paper_leg', 'paper_head', 'native_leg', 'native_head']
    fig, axs = plt.subplots(4, 4, figsize=(10, 8.3), layout='constrained')
    rows = []
    for i, key in enumerate(keys):
        f, v = results[key]['f'], results[key]['s'].values
        peaks = np.array([r['threshold'] for r in cluster_rows if r['id']==key])
        k = len(peaks)
        # Use fixed starts, including peak/valley centroids, and select by
        # within-cluster SSE; reference thresholds and masks are not inputs.
        starts = [peaks, np.quantile(v, np.linspace(.1,.9,k)),
                  np.linspace(v.min(),v.max(),k+2)[1:-1]]
        candidates = []
        for start in starts:
            if len(np.unique(start)) != k:
                continue
            try:
                centers, _ = kmeans2(v, start, iter=100, minit='matrix', missing='raise')
            except ClusterError:
                continue
            candidates.append(np.sort(centers))
        def mse(ts):
            return float(np.min((v[:,None]-ts[None,:])**2,axis=1).mean())
        km = min(candidates,key=mse)
        a,b = np.digitize(f,peaks,right=True),np.digitize(f,km,right=True)
        rows.append(dict(id=key,T=40,samples=len(v),k=k,
                         peak_valley=';'.join(map(str,peaks)),kmeans=';'.join(map(str,km)),
                         peak_valley_nearest_mse=mse(peaks),kmeans_nearest_mse=mse(km),
                         label_change=float(np.mean(a!=b)),
                         high_class_change=float(np.mean((a==k)!=(b==k)))))
        bins = np.arange(257)-.5
        axs[i,0].hist(f.ravel(),bins=bins,color='#537a9d')
        axs[i,0].set(title=key.replace('_',' ')+' / input', xlim=(0,255), yticks=[])
        axs[i,1].hist(v,bins=bins,color='#537a9d')
        for j,t in enumerate(peaks):
            axs[i,1].axvline(t,color='#ac442d',lw=1,label='Peak/valley' if j==0 else None)
        for j,t in enumerate(km):
            axs[i,1].axvline(t,color='#20756e',ls='--',lw=1.1,label='K-means' if j==0 else None)
        axs[i,1].set(title='Boundary samples',xlim=(0,255),yticks=[])
        if i==0:
            axs[i,1].legend(fontsize=7)
        draw_panel(axs[i,2], (a==k)*255, 'Highest class / peak-valley')
        draw_panel(axs[i,3], (b==k)*255, 'Highest class / K-means')
    for ax in axs[-1,:2]:
        ax.set_xlabel('Gray level')
    return fig, rows


def paired_controls(results, T):
    rows = []
    for key, d in results.items():
        f, s = d['f'], d['s']
        # One midpoint per accepted edge: same support and sample weighting.
        midpoint = s.endpoint_values.mean(axis=1)
        # Verify the algebra independently of subtraction of the two means.
        delta = np.mean((s.alpha - .5)*np.diff(s.endpoint_values, axis=1).ravel())
        np.testing.assert_allclose(s.mean - midpoint.mean(), delta, atol=1e-12)
        interior = np.zeros(f.shape, bool)
        interior[1:-1, 1:-1] = d['g'][1:-1, 1:-1] >= T
        zero = sample_from_fields(f, d['g'], d['l'], T=0)
        for name, values in [('midpoint_same_edges', midpoint),
                             ('gradient_interior', f[interior]),
                             ('zero_crossing_interpolated', zero.values)]:
            if not values.size:
                raise ValueError(f'No samples: {key} / {name}')
            t = float(values.mean())
            rows.append(dict(id=key, control=name, T=T, samples=len(values),
                             full_samples=len(s.values), threshold=t, full=s.mean,
                             delta=t-s.mean, change=float(np.mean((f>t)!=(f>s.mean)))))
    return rows


def paper_noise(code, draw_panel):
    manifest = json.loads((code/'evidence'/'paper_noise_manifest.json').read_text(encoding='utf8'))
    fig, axs = plt.subplots(2, 4, figsize=(9.1, 4.35), layout='constrained')
    rows = []
    for j, (item, pub) in enumerate(zip(manifest, [126, 127, 124, 128], strict=True)):
        path = code/item['file']
        if hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
            raise ValueError(f'Input hash mismatch: Fig. 24({item["panel"]})')
        with Image.open(path) as im:
            f = np.asarray(im.convert('L'))
        draw_panel(axs[0,j], f, 'Fig. 24('+item['panel']+')')
        for T in [40, 100, 200]:
            s = boundary_samples(f, T=T)
            t = s.mean
            rows.append(dict(panel=item['panel'], T=T, n_samples=len(s.values), paper_t=pub,
                             mean=t, peak=dominant_peak(s.values), delta=t-pub,
                             changed_vs_paper=float(np.mean((f>t)!=(f>pub))) if len(s.values) else ''))
            if T == 40:
                if not len(s.values):
                    raise ValueError('No accepted Fig. 24 samples at T=40.')
                draw_panel(axs[1,j], (f>t)*255, f'T=40, t={t:.2f}')
                out = code/'data'/'masks'/('fig24_'+item['panel'])
                out.mkdir(parents=True, exist_ok=True)
                Image.fromarray(((f>t)*255).astype(np.uint8)).save(out/'boundary_mean.png')
    return fig, rows
