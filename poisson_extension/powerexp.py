"""powerexp: a real-data version of the paper's power-spectrum experiment (their Fig. 4).

Task (one real scan, no synthetic signal): the network sees a smoothed copy of the shape (its
coordinates projected on the first K0 Laplace-Beltrami modes) and must output the real coordinates.
Everything above mode K0 is the scan's own detail, which the network has to produce.
This is a fitting task on a single shape, like the paper's (they fit one animated sheet).

Measured, per Laplace-Beltrami mode k (first N_EIG modes):
  P_true(k)  = sum_c <x_c, psi_k>_M^2        power of the real geometry
  P_pred(k)  = sum_c <xhat_c, psi_k>_M^2     power of the network output
  E(k)       = sum_c <xhat_c - x_c, psi_k>_M^2   error power
  F(k)       = max over channels of the normalised power of the last block's features (the paper's plot)
"""
import time, numpy as np, torch
from . import bandbench as bb


def setup(D, k0=16):
    E, m = D["evecs"], D["mass"]
    X = torch.tensor(D["V"], dtype=torch.float32, device=D["device"])        # (V, 3), area 4*pi, centred
    a = E.T @ (m[:, None] * X)                                                # (N_EIG, 3)
    X_in = E[:, :k0] @ a[:k0]
    return X_in.unsqueeze(0), X.unsqueeze(0)


def spectra(D, Y):
    """Y: (V, C) -> (N_EIG,) power per mode summed over channels, and energy above the last mode."""
    E, m = D["evecs"], D["mass"]
    c = E.T @ (m[:, None] * Y)
    tot = (m[:, None] * Y ** 2).sum()
    return (c ** 2).sum(1), (tot - (c ** 2).sum()).clamp(min=0)


def feature_power(D, H):
    """The paper's quantity: each channel normalised to unit M-norm, power per mode, max over channels."""
    E, m = D["evecs"], D["mass"]
    H = H - (m[:, None] * H).sum(0, keepdim=True) / m.sum()
    H = H / torch.sqrt((m[:, None] * H ** 2).sum(0, keepdim=True)).clamp(min=1e-12)
    return ((E.T @ (m[:, None] * H)) ** 2).max(1).values


def run(D, model_name, seed, steps=3000, lr=3e-3, k0=16, log=print, log_every=500):
    X_in, X = setup(D, k0)
    torch.manual_seed(seed)
    model, fwd = bb.make_model(model_name, D, c_in=3, c_out=3)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-5)
    w = D["mass_w"].view(1, -1, 1)
    guard = bb.DivergenceGuard(model, opt, sched, log=log)
    t0 = time.time(); model.train()
    for step in range(steps):
        opt.zero_grad()
        loss = (w * (fwd(model, X_in) - X) ** 2).sum()
        if guard.accept_loss(step, loss):
            loss.backward(); gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            if guard.accept_grad(step, gn):
                opt.step(); guard.after_step(step, loss.item())
        sched.step()
        if (step + 1) % log_every == 0:
            log(f"  [{model_name} s{seed}] step {step+1}/{steps} loss {loss.item():.3e} ({time.time()-t0:.0f}s)")
    model.eval()
    with torch.no_grad():
        pred, H = fwd(model, X_in, True)
        P_true, R_true = spectra(D, X[0]); P_pred, R_pred = spectra(D, pred[0])
        E_k, R_err = spectra(D, pred[0] - X[0]); Fk = feature_power(D, H[0])
        rel = float((w * (pred - X) ** 2).sum() / (w * (X - (w * X).sum(1, keepdim=True)) ** 2).sum())
    if not np.isfinite(rel):
        raise RuntimeError(f"{model_name} seed {seed}: result is not finite, NOT saved")
    f = lambda t: t.detach().cpu().numpy().tolist()
    return {"mesh": D["spec"], "model": model_name, "seed": seed, "steps": steps, "k0": k0, "train_sec": time.time() - t0,
            "n_params": sum(p.numel() for p in model.parameters()), "final_loss": loss.item(), "rel_err": rel,
            "P_true": f(P_true), "P_pred": f(P_pred), "E": f(E_k), "feat_power": f(Fk),
            "guard": guard.events, "above_last_mode": {"true": float(R_true), "pred": float(R_pred), "err": float(R_err)},
            "evals": D["evals_np"].tolist()}


def band_table(res, edges=(1, 16, 64, 256, 1024)):
    """Relative error energy and predicted/true power ratio in log-spaced bands of mode index."""
    P, Q, E = (np.array(res[k]) for k in ("P_true", "P_pred", "E"))
    out = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = slice(lo, min(hi, len(P)))
        out[f"{lo}-{hi-1}"] = {"err_over_true": float(E[s].sum() / P[s].sum()), "pred_over_true": float(Q[s].sum() / P[s].sum())}
    return out
