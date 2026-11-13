"""Independent numerical / geometric checks; no published answer tuning."""
import json
from pathlib import Path
import unittest
import numpy as np
from boundary import (derivatives, sample_from_fields, boundary_samples,
                      otsu, kapur, segment, cluster_thresholds, PREWITT_X,
                      PREWITT_Y, LAPLACIAN_8)


def loop_oracle(f, g, lap, T):
    """Straight cell traversal, independently deduplicated by endpoint pair."""
    edges = {}
    for y in range(1, f.shape[0]-2):
        for x in range(1, f.shape[1]-2):
            local = []
            for a, b in [((y,x),(y,x+1)), ((y+1,x),(y+1,x+1)),
                         ((y,x),(y+1,x)), ((y,x+1),(y+1,x+1))]:
                if lap[a]*lap[b] < 0 and g[a]+g[b] >= 2*T:
                    alpha = -lap[a]/(lap[b]-lap[a])
                    local.append(((a,b), f[a]+alpha*(f[b]-f[a])))
            if len(local) >= 2:
                edges.update(local)
    return np.sort(list(edges.values()))


class AlgorithmChecks(unittest.TestCase):
    def test_constant_and_ramp(self):
        for f in [np.full((12,14),77.), np.tile(np.arange(14), (12,1))]:
            _, _, lap = derivatives(f)
            np.testing.assert_allclose(lap[1:-1,1:-1],0,atol=1e-12)
            self.assertEqual(len(boundary_samples(f,0).values),0)

    def test_hand_computed_convolution(self):
        f=np.arange(49.).reshape(7,7)**2
        _,g,l=derivatives(f)
        patch=f[2:5,2:5]
        self.assertAlmostEqual(g[3,3],np.hypot(np.sum(patch*PREWITT_X),np.sum(patch*PREWITT_Y)))
        self.assertAlmostEqual(l[3,3],np.sum(patch*LAPLACIAN_8))

    def test_known_subpixel_interpolation(self):
        f=np.full((5,6),20.);f[:,3:]=220
        lap=np.full_like(f,-2.);lap[:,3:]=6
        g=np.full_like(f,100.)
        s=sample_from_fields(f,g,lap,T=100)
        np.testing.assert_allclose(s.values,70)
        np.testing.assert_allclose(s.alpha,.25)
        self.assertEqual(len(s.values),3)
        np.testing.assert_allclose(s.xy[:,0],2.25)
        self.assertEqual(len(sample_from_fields(f,g,lap,T=100.01).values),0)

    def test_strict_zero_policy(self):
        f=np.tile(np.arange(7.),(7,1));g=f*0+100
        lap=np.tile(np.array([-1,-1,-1,0,1,1,1]),(7,1))
        self.assertEqual(sample_from_fields(f,g,lap,T=0).values.size,0)
        self.assertGreater(sample_from_fields(f,g,lap,T=0,strict=False).values.size,0)

    def test_vectorised_vs_independent_cells(self):
        rng=np.random.default_rng(9203)
        for shape in [(5,6),(8,9),(11,7)]:
            for T in [0,40,200]:
                f=rng.uniform(0,255,shape);f,g,l=derivatives(f)
                expected=loop_oracle(f,g,l,T)
                actual=np.sort(sample_from_fields(f,g,l,T=T).values)
                np.testing.assert_allclose(actual,expected,atol=1e-11)

    def test_transpose_and_laplacian_sign(self):
        rng=np.random.default_rng(9);f=rng.uniform(0,255,(16,19))
        f,g,l=derivatives(f);a=sample_from_fields(f,g,l,T=50)
        b=sample_from_fields(f,g,-l,T=50)
        c=sample_from_fields(f.T,g.T,l.T,T=50)
        np.testing.assert_allclose(np.sort(a.values),np.sort(b.values),atol=1e-10)
        np.testing.assert_allclose(np.sort(a.values),np.sort(c.values),atol=1e-10)

    def test_affine_gray_level_equivariance(self):
        rng=np.random.default_rng(5);f=rng.uniform(0,100,(20,21))
        a=boundary_samples(f,T=40);b=boundary_samples(2*f+17,T=80)
        np.testing.assert_allclose(np.sort(b.values),2*np.sort(a.values)+17,atol=1e-10)

    def test_interpolation_bounds_and_sse_minimum(self):
        f=np.random.default_rng(8).uniform(0,255,(40,40));s=boundary_samples(f,40)
        self.assertTrue(np.all((s.alpha>0)&(s.alpha<1)))
        self.assertTrue(np.all(s.values>=s.endpoint_values.min(axis=1)))
        self.assertTrue(np.all(s.values<=s.endpoint_values.max(axis=1)))
        best=np.sum((s.values-s.mean)**2)
        for delta in [-20,-1,.01,1,20]:
            self.assertGreater(np.sum((s.values-s.mean-delta)**2),best)

    def test_otsu_against_bruteforce(self):
        f=np.random.default_rng(3).integers(0,256,(30,30));flat=f.ravel()
        scores=[]
        for t in range(256):
            a=flat[flat<=t];b=flat[flat>t]
            scores.append(len(a)*len(b)*(a.mean()-b.mean())**2 if len(a) and len(b) else -1)
        self.assertEqual(otsu(f),int(np.argmax(scores)))

    def test_kapur_against_bruteforce(self):
        f=np.random.default_rng(2).integers(0,256,(30,30))
        h=np.bincount(f.ravel(),minlength=256);scores=[]
        for t in range(256):
            total=0
            if h[:t+1].sum()==0 or h[t+1:].sum()==0:
                scores.append(-np.inf);continue
            for part in [h[:t+1],h[t+1:]]:
                p=part[part>0]/part.sum();total-=np.sum(p*np.log(p))
            scores.append(total)
        self.assertEqual(kapur(f),int(np.argmax(scores)))

    def test_cluster_known_distributions(self):
        v=np.r_[np.full(100,40.),np.full(100,120.),np.full(100,210.)]
        means,info=cluster_thresholds(v,3)
        np.testing.assert_allclose(means,[40,120,210])
        self.assertEqual(info['counts'],[100,100,100])

    def test_empty_samples_and_constant_baselines(self):
        self.assertEqual(otsu(np.full((5,5),55)),55)
        self.assertEqual(kapur(np.full((5,5),55)),55)
        with self.assertRaises(ValueError):segment(np.ones((4,4)),float('nan'))
        with self.assertRaises(ValueError):cluster_thresholds([],2)
        with self.assertRaises(ValueError):boundary_samples(np.ones((5,5)),-1)


if __name__=='__main__':
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(AlgorithmChecks)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    out=Path(__file__).resolve().parent/'evidence'/'algorithm_checks.json'
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(dict(tests=result.testsRun,failures=len(result.failures),
                                   errors=len(result.errors),passed=result.wasSuccessful()),indent=2),encoding='utf8')
    raise SystemExit(not result.wasSuccessful())
