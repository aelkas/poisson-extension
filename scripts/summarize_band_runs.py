"""Tables (mean ± std over seeds) and the per-band figure from a folder of band-benchmark run files.

    python scripts/summarize_band_runs.py results/band_benchmark/runs results/band_benchmark
"""
import glob, json, os, sys
import torch
from poisson_extension import analysis as an, bandbench as bb

runs_dir, out_dir = sys.argv[1], sys.argv[2]
here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(runs_dir, "*_s[0-9].json")))]
R = [r for r in R if bb.is_valid_result(r)]
for r in R:
    r["mesh"] = an.MESH_LABEL(r["mesh"])
meshes = [m for m in ["icosphere", "dragon", "lucy", "armadillo"] if any(r["mesh"] == m for r in R)]
models = [m for m in ["official", "screened", "dn64", "dn128", "dn256", "mlp"] if any(r["model"] == m for r in R)]
evals = {}
for m in meshes:
    spec = "icosphere" if m == "icosphere" else os.path.join(here, "meshes", f"{m}_2562.obj")
    evals[m] = bb.build(spec, torch.device("cpu"))["evals_np"].tolist()
parts = ["## R² (%) per band, mean ± sample std over seeds\n", an.band_table(R, "band_r2", meshes, models),
         "\n\n## Missed (% of band energy: the band's own modes in the wrong amount)\n", an.band_table(R, "missed", meshes, models),
         "\n\n## Leaked (% of band energy: other bands' modes let through)\n", an.band_table(R, "leaked", meshes, models),
         "\n\n## Per-mode routing score (%) by distance to the nearest cut-off (decades of eigenvalue)\n", an.transition_table(R, evals)]
g = [f"{r['mesh']} {r['model']} seed {r['seed']}: {r['guard']['skipped']} skipped steps, {r['guard']['rollbacks']} rollbacks"
     for r in R if r.get("guard") and (r["guard"]["skipped"] or r["guard"]["rollbacks"])]
parts.append("\n\n## Divergence guard interventions\n" + ("\n".join(g) if g else "none"))
parts.append("\n\n## Parameters\n" + ", ".join(sorted({f"{r['model']}: {r['n_params']:,}" for r in R})))
os.makedirs(out_dir, exist_ok=True)
open(os.path.join(out_dir, "tables.md"), "w").write("\n".join(parts))
an.band_figure(R, meshes, models, os.path.join(out_dir, "band_r2_by_shape.png"))
print("\n".join(parts))
