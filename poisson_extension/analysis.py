"""Summaries and figures for the band benchmark and the power experiment."""
import numpy as np
import matplotlib.pyplot as plt

BANDS = ["Low", "Mid", "High-1", "High-2"]
MODEL_LABEL = {"official": "Official PoissonNet", "screened": "Screened PoissonNet (fixed decade grid)",
               "dn64": "DiffusionNet K=64", "dn128": "DiffusionNet K=128", "dn256": "DiffusionNet K=256", "mlp": "Local MLP (control)"}
MESH_LABEL = lambda s: "icosphere" if s == "icosphere" else s.split("/")[-1].split("_")[0].replace("xyzrgb", "dragon")


def group(results):
    g = {}
    for r in results:
        g.setdefault((MESH_LABEL(r["mesh"]), r["model"]), []).append(r)
    return g


def band_table(results, key="band_r2", meshes=None, models=None):
    """Markdown table: mean ± sample std over seeds (n shown)."""
    g = group(results)
    meshes = meshes or sorted({m for m, _ in g}); models = models or sorted({k for _, k in g})
    lines = ["| shape | model | n | " + " | ".join(BANDS) + " |", "|---|---|---|" + "---|" * len(BANDS)]
    for me in meshes:
        for mo in models:
            rs = g.get((me, mo))
            if not rs: continue
            A = np.array([[r[key][b] for b in BANDS] for r in rs])
            sd = A.std(0, ddof=1) if len(rs) > 1 else np.full(4, np.nan)
            cells = [f"{m:.1f} ± {s:.1f}" if len(rs) > 1 else f"{m:.1f}" for m, s in zip(A.mean(0), sd)]
            lines.append(f"| {me} | {MODEL_LABEL.get(mo, mo)} | {len(rs)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def transition_table(results, evals_by_mesh, bins=(0, .05, .1, .2, .3, .5, 10)):
    """Per-mode routing score (100*(1 - total error / mode energy)) grouped by distance to the nearest cut-off."""
    g = group(results); rows = []
    for (me, mo), rs in sorted(g.items()):
        ev = np.array(evals_by_mesh[me])[1:]
        sc = []
        for r in rs:
            E = np.array(r["err_mode_band"]); var = np.array(r["var_mode"])
            edges = np.array([0.5 * (r["bands"][i]["lam_max"] + r["bands"][i + 1]["lam_min"]) for i in range(3)])
            d = np.abs(np.log10(ev[:, None]) - np.log10(edges[None])).min(1)
            s = 100 * (1 - E[:, 1:].sum(0) / np.maximum(var[1:], 1e-12))
            sc.append([s[(d >= lo) & (d < hi)].mean() for lo, hi in zip(bins[:-1], bins[1:])])
        sc = np.array(sc)
        rows.append((me, mo, len(rs), sc.mean(0), sc.std(0, ddof=1) if len(rs) > 1 else np.full(sc.shape[1], np.nan)))
    hdr = "| shape | model | n | " + " | ".join(f"{lo}–{hi}" for lo, hi in zip(bins[:-1], bins[1:])) + " |"
    lines = [hdr, "|---|---|---|" + "---|" * (len(bins) - 1)]
    for me, mo, n, m, s in rows:
        lines.append(f"| {me} | {MODEL_LABEL.get(mo, mo)} | {n} | " + " | ".join(f"{a:.1f}" for a in m) + " |")
    return "\n".join(lines)


def band_figure(results, meshes, models, path=None):
    g = group(results)
    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    cols = plt.cm.tab10(np.arange(len(meshes)))
    for ax, mo in zip(axes, models):
        w = 0.8 / len(meshes)
        for i, me in enumerate(meshes):
            rs = g.get((me, mo))
            if not rs: continue
            A = np.array([[r["band_r2"][b] for b in BANDS] for r in rs])
            err = A.std(0, ddof=1) if len(rs) > 1 else None
            ax.bar(np.arange(4) + (i - (len(meshes) - 1) / 2) * w, A.mean(0), w, yerr=err, capsize=2, color=cols[i],
                   label=f"{me} (n={len(rs)})")
            ax.scatter(np.repeat(np.arange(4) + (i - (len(meshes) - 1) / 2) * w, len(rs)), A.T.ravel(), s=6, color="k", zorder=3)
        ax.axhline(25, color="gray", ls=":", lw=1)
        ax.set_xticks(range(4)); ax.set_xticklabels(BANDS); ax.set_title(MODEL_LABEL.get(mo, mo), fontsize=10)
        ax.set_ylim(0, 102); ax.grid(axis="y", alpha=.3)
    axes[0].set_ylabel("test $R^2$ (%)"); axes[0].legend(fontsize=8, loc="lower left")
    plt.tight_layout()
    if path: plt.savefig(path, dpi=150)
    return fig


def power_figure(power_results, path=None, n_bins=40):
    """Per shape: true vs predicted power per mode (top) and error/true power (bottom), log-binned."""
    meshes = sorted({MESH_LABEL(r["mesh"]) for r in power_results})
    models = [m for m in ["official", "screened", "dn128", "mlp"] if any(r["model"] == m for r in power_results)]
    fig, axes = plt.subplots(3, len(meshes), figsize=(5 * len(meshes), 9), squeeze=False, sharex=True)
    for j, me in enumerate(meshes):
        rs = [r for r in power_results if MESH_LABEL(r["mesh"]) == me]
        P = np.array(rs[0]["P_true"]); K = len(P)
        edges = np.unique(np.round(np.geomspace(1, K, n_bins)).astype(int)); cen = np.sqrt(edges[:-1] * edges[1:])
        binsum = lambda x: np.array([x[a:b].sum() for a, b in zip(edges[:-1], edges[1:])])
        axes[0, j].plot(cen, binsum(P), "k-", lw=2.2, label="real geometry")
        for i, mo in enumerate(models):
            rr = [r for r in rs if r["model"] == mo]
            if not rr: continue
            Q = np.array([binsum(np.array(r["P_pred"])) for r in rr]); E = np.array([binsum(np.array(r["E"])) / binsum(P) for r in rr])
            Fp = np.array([binsum(np.array(r["feat_power"])) / np.diff(edges) for r in rr])
            c = f"C{i}"
            axes[0, j].plot(cen, Q.mean(0), color=c, lw=1.4, label=f"{MODEL_LABEL[mo]} (n={len(rr)})")
            axes[1, j].plot(cen, E.mean(0), color=c, lw=1.4)
            if len(rr) > 1: axes[1, j].fill_between(cen, E.min(0), E.max(0), color=c, alpha=.2)
            axes[2, j].plot(cen, Fp.mean(0), color=c, lw=1.4)
        axes[0, j].set_title(me); axes[0, j].set_yscale("log"); axes[1, j].set_yscale("log"); axes[2, j].set_yscale("log")
        k0 = rs[0]["k0"]
        for a in axes[:, j]:
            a.axvline(k0, color="gray", ls="--", lw=1); a.set_xscale("log"); a.grid(alpha=.3, which="both")
        axes[2, j].set_xlabel("Laplace–Beltrami mode index k")
    axes[0, 0].set_ylabel("power per bin"); axes[1, 0].set_ylabel("error power / true power"); axes[2, 0].set_ylabel("last-block features:\nmax-channel power (paper)")
    axes[0, 0].legend(fontsize=7)
    plt.tight_layout()
    if path: plt.savefig(path, dpi=150)
    return fig
