# Best band score reachable by filters built from the screened solve, no training.
# Per mode k with eigenvalue lam, the candidate filters are polynomials (degree <= deg) in g_m = lam/(lam+alpha_m).
# Band b's target filter is 1 on its modes, 0 elsewhere. Every band has equal energy, spread evenly over its modes,
# so mode k carries weight 1/n_band(k). Score = 100 * (1 - weighted squared error / band energy).
import sys, itertools, numpy as np, torch
sys.path.insert(0, "/tmp/work/ext/poissonnet"); sys.path.insert(0, "/tmp/work/code")
import bandbench as bb
def bands_for(ev, targets):
    cuts = [bb.find_gap_index(ev, t) for t in targets]
    edges = [1] + cuts + [len(ev)]
    return list(zip(edges[:-1], edges[1:]))
def capacity(ev, bands, alphas, deg):
    lam = ev[1:]; n = len(ev)
    g = [lam / (lam + a) for a in alphas]
    feats = [np.ones_like(lam)]
    for d in range(1, deg + 1):
        for c in itertools.combinations_with_replacement(range(len(g)), d):
            feats.append(np.prod([g[i] for i in c], 0))
    X = np.stack(feats, 1)
    w = np.zeros(n - 1)
    for a, b in bands: w[a - 1:b - 1] = 1.0 / (b - a)
    sw = np.sqrt(w); out = []
    for a, b in bands:
        y = np.zeros(n - 1); y[a - 1:b - 1] = 1
        coef, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
        err = (w * (X @ coef - y) ** 2).sum()
        out.append(100 * (1 - err))
    return out
D = bb.build("/tmp/work/meshes/xyzrgb_dragon_2562.obj", torch.device("cpu")); ev = D["evals_np"]
settings = {"4 bands (current)": [35, 120, 500], "5 bands": [25, 76, 230, 700], "6 bands": [25, 58, 132, 305, 700]}
for name, t in settings.items():
    bands = bands_for(ev, t)
    print(f"\n{name}: modes", [(a, b - 1) for a, b in bands], "cut lambdas", [round(0.5 * (ev[b - 1] + ev[b]), 1) for a, b in bands[:-1]])
    for alphas, lab in [((1, 10, 100, 1000), "alpha 1,10,100,1000"), ((1, 3.16, 10, 31.6, 100, 316, 1000), "7 alphas, half-decade")]:
        for deg in (1, 2, 3):
            print(f"   {lab:22s} degree {deg}:", " / ".join(f"{x:.1f}" for x in capacity(ev, bands, alphas, deg)))
