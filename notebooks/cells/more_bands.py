# ==============================================================================
# More bands: does the screened PoissonNet with the usual 4 screening values
# (alpha = 1, 10, 100, 1000, fixed) still separate 5 or 6 bands?
#
# Paste at the end of PoissonNet_band_benchmark_real_scans_v3.ipynb, after sections 0-2
# (it uses bb, DS, EXP_DIR, device). Same protocol as the 4-band runs: equal energy per band,
# width 64, 4 blocks, 2,812 steps of batch 32, fixed 1,000-signal test set, divergence guard.
# The pointwise floor is now 1/n_bands: 20% with 5 bands, 16.7% with 6.
#
# Bands: cut-offs at the largest eigenvalue gap near log-spaced mode indices
#   5 bands: near modes 25, 76, 230, 700        (each band ~3x wider than the previous in lambda)
#   6 bands: near modes 25, 58, 132, 305, 700   (~2.2x per band: narrower than a decade)
#
# Run order (stop whenever; every finished run is saved to Drive and skipped on restart):
#   1. screened, dragon, 4 bands, seed 0        (the 4-band reference, not run yet on the scans)
#   2. screened and DiffusionNet K=64, dragon, 5 and 6 bands, seed 0
#   3. official PoissonNet, dragon, 5 and 6 bands, seed 0
#   4. screened with 8 half-decade alphas (1 ... 3162), 5 and 6 bands, seed 0
#   5. everything again for seeds 1 and 2
# Times on an L4: screened ~20 min, official ~18 min, DiffusionNet ~4 min.
# Steps 1-2 (~70 min) answer the question; 1-4 take about 2.5 hours.
# ==============================================================================
import os, json, time, copy
import numpy as np, torch

NB_DIR = os.path.join(EXP_DIR, "band_runs_nbands"); os.makedirs(NB_DIR, exist_ok=True)
CUT_TARGETS = {4: (35, 120, 500), 5: (25, 76, 230, 700), 6: (25, 58, 132, 305, 700)}
ALPHAS_4 = (1.0, 10.0, 100.0, 1000.0)
ALPHAS_8 = tuple(float(10 ** (k / 2)) for k in range(8))          # 1, 3.16, 10, ..., 3162

def with_bands(D0, targets):
    """Same mesh and operators, bands cut near the given mode indices (same gap rule as before)."""
    D = dict(D0); ev = D["evals_np"]
    cuts = [bb.find_gap_index(ev, t) for t in targets]
    edges = [1] + cuts + [D["n_v"]]
    D["bands"] = [(f"B{i+1}", a, b) for i, (a, b) in enumerate(zip(edges[:-1], edges[1:]))]
    D["band_evecs"] = [D["evecs"][:, a:b].contiguous() for (_, a, b) in D["bands"]]
    return D

# Safe to re-run in the same kernel: reload bandbench so make_model is the clean original
# (an earlier run of this cell may have patched it), then wrap it once.
import importlib, bandbench
bb = importlib.reload(bandbench)
_MAKE_MODEL_CLEAN = bb.make_model
def _make_model_any_bands(name, D, c_in=1, c_out=4):
    return _MAKE_MODEL_CLEAN(name, D, c_in=c_in, c_out=len(D["bands"]))   # one output per band
bb.make_model = _make_model_any_bands

def run_one(shape, nb, model, seed):
    tag = model if model != "screened8" else "screened8"
    path = os.path.join(NB_DIR, f"{shape}_{nb}b_{tag}_s{seed}.json")
    if os.path.exists(path) and bb.is_valid_result(json.load(open(path))):
        return json.load(open(path))
    D = with_bands(DS[shape], CUT_TARGETS[nb])
    bb.SCREEN_ALPHAS = ALPHAS_8 if model == "screened8" else ALPHAS_4
    print(f"=== {shape} | {nb} bands | {model} | seed {seed} | cut lambdas "
          f"{[round(float(0.5 * (D['evals_np'][b-1] + D['evals_np'][b])), 1) for _, a, b in D['bands'][:-1]]}")
    t0 = time.time()
    try:
        r, m = bb.run(D, "screened" if model == "screened8" else model, seed, log=print, log_every=500)
    except RecursionError:
        raise                                   # a code bug, not a diverged run: stop loudly
    except RuntimeError as e:
        print("    FAILED, not saved:", e); return None
    finally:
        bb.SCREEN_ALPHAS = ALPHAS_4
    r["n_bands"], r["variant"] = nb, model
    r["alphas"] = list(ALPHAS_8 if model == "screened8" else ALPHAS_4) if model.startswith("screened") else None
    json.dump(r, open(path, "w"))
    print("    R^2: " + " | ".join(f"{k} {v:.1f}" for k, v in r["band_r2"].items()) + f"  ({time.time()-t0:.0f}s)")
    del m; torch.cuda.empty_cache()
    return r

PLAN_NB = [("dragon", 4, "screened", 0)]
for seed in (0, 1, 2):
    PLAN_NB += [("dragon", nb, mo, seed) for mo in ("screened", "dn64") for nb in (5, 6)]
    PLAN_NB += [("dragon", nb, "official", seed) for nb in (5, 6)]
    PLAN_NB += [("dragon", nb, "screened8", seed) for nb in (5, 6)]
    if seed > 0: PLAN_NB += [("dragon", 4, "screened", seed)]

for job in PLAN_NB:
    run_one(*job)

# ------------------------------------------------------------------------------ summary
def summary():
    rows = {}
    for f in sorted(os.listdir(NB_DIR)):
        if not f.endswith(".json"): continue
        r = json.load(open(os.path.join(NB_DIR, f)))
        if not bb.is_valid_result(r): continue
        rows.setdefault((r["n_bands"], r["variant"]), []).append(r)
    for (nb, mo), rs in sorted(rows.items()):
        A = np.array([list(r["band_r2"].values()) for r in rs])
        sd = A.std(0, ddof=1) if len(rs) > 1 else np.zeros(A.shape[1])
        lam = [f"{b['lam_min']:.0f}-{b['lam_max']:.0f}" for b in rs[0]["bands"]]
        print(f"{nb} bands | {mo:10s} | n={len(rs)} | " +
              " | ".join(f"{m:5.1f}±{s:.1f}" for m, s in zip(A.mean(0), sd)) + f"   (lambda ranges {lam})")
summary()
