"""bandbench: the 4-band spectral filter benchmark (Low / Mid / High-1 / High-2) on any mesh.

Faithful port of `PoissonNet_vs_TD4_DiffusionNet_Full2562_90k_learned_alpha.ipynb`:
same operators, data generator, band rule, models, optimiser, schedule, steps and metrics.
Differences: any mesh can replace the deformed icosphere; the official PoissonNet is run with a
sparse G shared by the batch (same maths as the densified G, much less memory); CPU or GPU.

Models: mlp | official | screened | screened_gelu | dn128 | dn256
  official      : published PoissonNet (L + 1e-6 I solve, GELU length nonlinearity in the gradient MLP)
  screened      : 4 screened solves (L + alpha M, alpha fixed at 1, 10, 100, 1000) and the gradient MLP
                  with a bounded length nonlinearity, sigmoid(|z| + b) z/|z| as written in the paper
                  (the official code uses GELU(|z| + b) z/|z|, which is unbounded and blows up on meshes
                  whose face gradients exceed the training range)
  screened_gelu : the screened model with the official GELU (all screened results before 2026-12-10)
"""
import json, math, os, time
import numpy as np, scipy.sparse as sp, torch, torch.nn as nn, igl, trimesh, cholespy
from scipy.sparse.csgraph import connected_components

from networks.PoissonNet import PoissonNet as OfficialPoissonNet, PoissonBlock as OfficialPoissonBlock, ComplexLayer as OfficialComplexLayer
from networks.common import vertices_to_faces


# ============================================================================ meshes
def make_asymmetric_icosphere(subdivisions=4):
    mesh = trimesh.creation.icosphere(subdivisions=subdivisions, radius=1.0)
    V = np.asarray(mesh.vertices, dtype=np.float64); F = np.asarray(mesh.faces, dtype=np.int64)
    x, y, z = V[:, 0], V[:, 1], V[:, 2]
    V = np.stack([1.15 * x + 0.12 * np.sin(2.0 * y) * z, 0.92 * y + 0.10 * np.cos(2.0 * z) * x,
                  1.03 * z + 0.08 * x * y], axis=1)
    return V, F


def prepare_scan(src_obj, n_vertices=2562):
    """Real scan -> largest piece -> holes filled -> manifold edge-collapse decimation (libigl)
    to exactly n_vertices for a genus-0 surface. Returns V, F and a quality report."""
    m = trimesh.load(src_obj, process=True)
    m = max(m.split(only_watertight=False), key=lambda p: len(p.faces))
    trimesh.repair.fill_holes(m)
    V, F = np.asarray(m.vertices, float), np.asarray(m.faces, np.int64)
    n_faces = 2 * n_vertices - 2 * m.euler_number          # V - E + F = chi, E = 3F/2
    Vd, Fd, _, _ = igl.decimate(V, F.astype(np.int32), int(n_faces))
    m2 = trimesh.Trimesh(np.asarray(Vd, float), np.asarray(Fd, np.int64), process=True)
    m2.remove_unreferenced_vertices()
    V, F = np.asarray(m2.vertices, float), np.asarray(m2.faces, np.int64)
    ang = np.degrees(igl.internal_angles(V, F))
    C = igl.cotmatrix(V, F); off = (C - sp.diags(C.diagonal())).tocoo()
    rep = dict(n_vertices=len(V), n_faces=len(F), watertight=bool(m2.is_watertight),
               edge_manifold=bool(igl.is_edge_manifold(F)[0]), euler=int(m2.euler_number),
               min_angle_deg=float(ang.min()), pct_neg_cot_weights=float((off.data < 0).mean() * 100))
    return V, F, rep


def load_mesh(spec):
    if spec == "icosphere":
        return make_asymmetric_icosphere(4)
    m = trimesh.load(spec, process=False)
    return np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64)


# ============================================================================ operators + bands
def _sp2t(mat, device):
    mat = mat.tocoo()
    idx = torch.tensor(np.vstack([mat.row, mat.col]), dtype=torch.long)
    return torch.sparse_coo_tensor(idx, torch.tensor(mat.data, dtype=torch.float32), size=mat.shape).coalesce().to(device)


def find_gap_index(ev, target_k, window=6):
    lo, hi = max(2, target_k - window), min(len(ev) - 2, target_k + window)
    return lo + int(np.argmax(np.diff(ev[lo:hi + 1]))) + 1


def build(spec, device, band_targets=(35, 120, 500), n_eig=None):
    """All operators for one mesh, area normalised to 4*pi (as in the notebook).
    n_eig=None: full dense eigendecomposition (all |V| modes); else the n_eig lowest modes (sparse solver)."""
    V, F = load_mesh(spec)
    V = V - V.mean(0)
    V = V * np.sqrt((4.0 * np.pi) / (0.5 * igl.doublearea(V, F).sum()))
    n_v, n_f = len(V), len(F)
    L_cot = -igl.cotmatrix(V, F).tocsc()
    M_diag = np.asarray(igl.massmatrix(V, F, igl.MASSMATRIX_TYPE_VORONOI).diagonal()).clip(min=1e-12)
    ism = 1.0 / np.sqrt(M_diag)
    A = sp.diags(ism) @ L_cot @ sp.diags(ism); A = 0.5 * (A + A.T)
    if n_eig is None:
        evals, U = np.linalg.eigh(A.toarray())
    else:
        from scipy.sparse.linalg import eigsh
        evals, U = eigsh(A.tocsc(), k=n_eig, sigma=-1e-6, which="LM")
        o = np.argsort(evals); evals, U = evals[o], U[:, o]
    evals = np.clip(evals, 0, None); evecs = U * ism[:, None]                       # M-orthonormal

    # TD4 DiffusionNet per-vertex tangent gradients
    G_face = igl.grad(V, F).tocsc(); fa = 0.5 * igl.doublearea(V, F)
    vn = igl.per_vertex_normals(V, F); vn /= np.linalg.norm(vn, axis=1, keepdims=True).clip(min=1e-12)
    ref = np.zeros_like(vn); ref[:, 0] = 1.0; ref[np.abs(vn[:, 0]) > 0.9] = np.array([0.0, 1.0, 0.0])
    e1 = np.cross(vn, ref); e1 /= np.linalg.norm(e1, axis=1, keepdims=True).clip(min=1e-12); e2 = np.cross(vn, e1)
    Af2v = sp.coo_matrix((np.repeat(fa / 3.0, 3), (F.reshape(-1), np.repeat(np.arange(n_f), 3))), shape=(n_v, n_f)).tocsc()
    Af2v = sp.diags(1.0 / np.asarray(Af2v.sum(axis=1)).ravel().clip(min=1e-12)) @ Af2v
    Gx, Gy, Gz = (Af2v @ G_face[i * n_f:(i + 1) * n_f, :] for i in range(3))
    gradX = sp.diags(e1[:, 0]) @ Gx + sp.diags(e1[:, 1]) @ Gy + sp.diags(e1[:, 2]) @ Gz
    gradY = sp.diags(e2[:, 0]) @ Gx + sp.diags(e2[:, 1]) @ Gy + sp.diags(e2[:, 2]) @ Gz

    # intrinsic face gradient (PoissonNet), interleaved (2F, V) as in the official code
    v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    cr = np.cross(v1 - v0, v2 - v0); dbl = np.linalg.norm(cr, axis=1).clip(min=1e-12); nf = cr / dbl[:, None]
    u1 = (v1 - v0) / np.linalg.norm(v1 - v0, axis=1, keepdims=True).clip(min=1e-12); u2 = np.cross(nf, u1)
    g = [np.cross(nf, v2 - v1) / dbl[:, None], np.cross(nf, v0 - v2) / dbl[:, None], np.cross(nf, v1 - v0) / dbl[:, None]]
    rows = np.repeat(np.arange(n_f), 3)
    G_re = sp.coo_matrix((np.stack([np.sum(x * u1, 1) for x in g], 1).reshape(-1), (rows, F.reshape(-1))), shape=(n_f, n_v)).tocsr()
    G_im = sp.coo_matrix((np.stack([np.sum(x * u2, 1) for x in g], 1).reshape(-1), (rows, F.reshape(-1))), shape=(n_f, n_v)).tocsr()
    L_G = (G_re.T @ sp.diags(fa) @ G_re + G_im.T @ sp.diags(fa) @ G_im).tocsc()
    perm = np.empty(2 * n_f, dtype=np.int64); perm[0::2] = np.arange(n_f); perm[1::2] = n_f + np.arange(n_f)
    G_int = sp.vstack([G_re, G_im]).tocsr()[perm]

    if n_eig is None:
        c1, c2, c3 = (find_gap_index(evals, k) for k in band_targets)
        bands = [("Low", 1, c1), ("Mid", c1, c2), ("High-1", c2, c3), ("High-2", c3, n_v)]
    else:
        bands = []
    t = lambda a: torch.tensor(a, dtype=torch.float32, device=device)
    D = dict(spec=spec, device=device, V=V, F=F, n_v=n_v, n_f=n_f, evals_np=evals, evecs_np=evecs, L_G=L_G, M_diag=M_diag,
             evals=t(evals), evecs=t(evecs), mass=t(M_diag), faces=torch.tensor(F, dtype=torch.long, device=device),
             M_int=t(np.repeat(fa, 2)).unsqueeze(0), G_int=_sp2t(G_int, device), G_int_T=_sp2t(G_int.T.tocsr(), device),
             gradX=_sp2t(gradX, device), gradY=_sp2t(gradY, device), bands=bands)
    D["band_evecs"] = [D["evecs"][:, a:b].contiguous() for (_, a, b) in bands]
    D["total_area"] = D["mass"].sum(); D["mass_w"] = D["mass"] / D["total_area"]
    return D


@torch.no_grad()
def sample_batch(D, bs, generator=None):
    """One example: Gaussian coefficients in every band, each band scaled to the same energy, summed."""
    ys = []
    for psi in D["band_evecs"]:
        c = torch.randn((psi.shape[1], bs), device=D["device"], generator=generator)
        c = c * (torch.sqrt(D["total_area"]) / torch.linalg.norm(c, dim=0, keepdim=True).clamp(min=1e-8))
        ys.append((psi @ c).T)
    y = torch.stack(ys, -1)
    return y.sum(-1, keepdim=True), y


# ============================================================================ models
def sparse_mm_batched(spm, x):
    B, N, C = x.shape
    return torch.sparse.mm(spm, x.permute(1, 0, 2).reshape(N, B * C)).reshape(spm.shape[0], B, C).permute(1, 0, 2).contiguous()


class MiniMLP(nn.Module):
    def __init__(self, sizes, activation=nn.ReLU):
        super().__init__(); L = []
        for i in range(len(sizes) - 1):
            L.append(nn.Linear(sizes[i], sizes[i + 1]))
            if i < len(sizes) - 2: L.append(activation())
        self.layer = nn.Sequential(*L)
    def forward(self, x): return self.layer(x)


class SpectralDiffusion(nn.Module):
    def __init__(self, c):
        super().__init__(); self.diffusion_times = nn.Parameter(torch.zeros(c))
    def forward(self, x, ev, evecs, va):
        with torch.no_grad(): self.diffusion_times.data = torch.clamp(self.diffusion_times, min=1e-8)
        betas = torch.einsum("nk,bnc->bkc", evecs, va.view(1, -1, 1) * x)
        return torch.einsum("nk,bkc->bnc", evecs, torch.exp(-ev.view(1, -1, 1) * self.diffusion_times.view(1, 1, -1)) * betas)


class SpatialGradient(nn.Module):
    def __init__(self, c):
        super().__init__(); self.B_re = nn.Linear(c, c, bias=False); self.B_im = nn.Linear(c, c, bias=False)
    def forward(self, v):
        re, im = v[..., 0], v[..., 1]
        return torch.tanh(re * (self.B_re(re) - self.B_im(im)) + im * (self.B_re(im) + self.B_im(re)))


class DNBlock(nn.Module):
    def __init__(self, c):
        super().__init__(); self.diffusion = SpectralDiffusion(c); self.gradient_features = SpatialGradient(c)
        self.mlp = MiniMLP([3 * c, c, c, c])
    def forward(self, x, D, ev, evecs):
        xd = self.diffusion(x, ev, evecs, D["mass"])
        xg = self.gradient_features(torch.stack((sparse_mm_batched(D["gradX"], xd), sparse_mm_batched(D["gradY"], xd)), -1))
        return self.mlp(torch.cat((x, xd, xg), -1)) + x


class TD4DiffusionNet(nn.Module):
    def __init__(self, c_in=1, c_out=4, c=64, nb=4):
        super().__init__(); self.first_lin = nn.Linear(c_in, c); self.last_lin = nn.Linear(c, c_out)
        self.net = nn.ModuleList([DNBlock(c) for _ in range(nb)])
    def forward(self, x, D, ev, evecs, return_features=False):
        x = self.first_lin(x)
        for b in self.net: x = b(x, D, ev, evecs)
        return (self.last_lin(x), x) if return_features else self.last_lin(x)


class LocalMLP(nn.Module):
    def __init__(self, c_in=1, c_out=4, c=64, nb=4):
        super().__init__(); self.first_lin = nn.Linear(c_in, c); self.last_lin = nn.Linear(c, c_out)
        self.blocks = nn.ModuleList([MiniMLP([c, c, c, c]) for _ in range(nb)])
    def forward(self, x, return_features=False):
        x = self.first_lin(x)
        for b in self.blocks: x = x + b(x)
        return (self.last_lin(x), x) if return_features else self.last_lin(x)


def build_solver(A, device):
    A = A.tocoo()
    i32 = lambda a: torch.tensor(a, dtype=torch.int32, device=device)
    return cholespy.CholeskySolverF(A.shape[0], i32(A.row), i32(A.col),
                                    torch.tensor(A.data, dtype=torch.float32, device=device), cholespy.MatrixType.COO)


class Solve(torch.autograd.Function):
    """u = A^{-1} rhs for a (V, K) block, in chunks of 128 columns (cholespy CUDA limit). A is symmetric."""
    @staticmethod
    def _solve(solver, rhs2d):
        rhs2d = rhs2d.contiguous(); u = torch.empty_like(rhs2d)
        for j in range(0, rhs2d.shape[1], 128):
            r = rhs2d[:, j:j + 128].contiguous(); o = torch.empty_like(r); solver.solve(r, o); u[:, j:j + 128] = o
        return u
    @staticmethod
    def forward(ctx, rhs2d, solver):
        ctx.solver = solver; return Solve._solve(solver, rhs2d)
    @staticmethod
    def backward(ctx, g):
        return Solve._solve(ctx.solver, g), None


class SparsePoissonBlock(OfficialPoissonBlock):
    """Line-for-line the official PoissonBlock.forward, with a sparse G shared by the batch and S
    solvers on S equal channel groups. S=1 with the official (L + 1e-6 I) solver IS the official block."""
    def forward(self, x_in, D, solvers, **kw):
        B, Vn, C = x_in.shape
        grads_in = sparse_mm_batched(D["G_int"], x_in)
        x_face = vertices_to_faces(x_in, D["faces"].unsqueeze(0).expand(B, -1, -1))
        grads = self.grad_mlp(grads_in, x_face)
        rhs = sparse_mm_batched(D["G_int_T"], D["M_int"].unsqueeze(-1) * grads)
        S = len(solvers); cs = C // S; outs = []
        for m, sol in enumerate(solvers):
            r = rhs[..., m * cs:(m + 1) * cs]
            outs.append(Solve.apply(r.permute(1, 0, 2).reshape(Vn, B * cs), sol).reshape(Vn, B, cs).permute(1, 0, 2))
        u = torch.cat(outs, -1)
        vm = D["mass"].view(1, -1, 1)
        u = u - (u * vm).sum(1, keepdim=True) / vm.sum(1, keepdim=True)
        return self.vert_mlp(x_in, u, None, extra_features=None, mass=None), grads


class SigmoidComplexLayer(OfficialComplexLayer):
    """The official ComplexLayer with the length nonlinearity of the paper: z <- sigmoid(|z| + b) z/|z|,
    so every hidden complex feature has length < 1 (the official code uses GELU, unbounded)."""
    def forward(self, f_real, f_imag):
        y_real = self.lin_real(f_real) - self.lin_imag(f_imag)
        y_imag = self.lin_real(f_imag) + self.lin_imag(f_real)
        if self.nonlin:
            r = torch.sqrt(y_real ** 2 + y_imag ** 2 + 1e-8)
            scale = torch.sigmoid(r + self.mag_bias) / (r + 1e-8)
            y_real, y_imag = y_real * scale, y_imag * scale
        return y_real, y_imag


class SparsePoissonNet(OfficialPoissonNet):
    def __init__(self, c_in=1, c_out=4, C_width=64, n_blocks=4, config=None, length_act="gelu"):
        config = dict(config or {"cmlp_modulate": True})
        super().__init__(C_in=c_in, C_out=c_out, C_width=C_width, n_blocks=n_blocks, head="linear", outputs_at="vertices", config=config)
        self.blocks = nn.ModuleList([SparsePoissonBlock(in_c=C_width, out_c=C_width, width=C_width, extra_feats=0, config=config)
                                     for _ in range(n_blocks)])
        self.length_act = length_act
        if length_act == "sigmoid":                       # same parameters, same init; only forward changes
            for mod in self.modules():
                if type(mod) is OfficialComplexLayer:
                    mod.__class__ = SigmoidComplexLayer
        elif length_act != "gelu":
            raise ValueError(length_act)
    def forward(self, x, D, solvers, return_features=False):
        h = self.proj_in(x)
        for b in self.blocks: h, _ = b(h, D, solvers)
        return (self.head(h), h) if return_features else self.head(h)


SCREEN_ALPHAS = (1.0, 10.0, 100.0, 1000.0)   # untuned decade grid (the "fixed" screened run)


def make_model(name, D, c_in=1, c_out=4):
    """Returns (model, forward_fn). forward_fn(model, x, return_features=False)."""
    dev = D["device"]
    if name == "mlp":
        model = LocalMLP(c_in, c_out)
        return model.to(dev), lambda m, x, rf=False: m(x, return_features=rf)
    if name.startswith("dn"):
        K = int(name[2:]); model = TD4DiffusionNet(c_in, c_out)
        ev, vec = D["evals"][:K].contiguous(), D["evecs"][:, :K].contiguous()
        return model.to(dev), lambda m, x, rf=False: m(x, D, ev, vec, return_features=rf)
    if name == "official":
        sols = [build_solver(D["L_G"] + 1e-6 * sp.eye(D["n_v"]), dev)]       # the official regularisation
    elif name in ("screened", "screened_gelu"):
        sols = [build_solver(D["L_G"] + a * sp.diags(D["M_diag"]), dev) for a in SCREEN_ALPHAS]
    else:
        raise ValueError(name)
    model = SparsePoissonNet(c_in, c_out, length_act="sigmoid" if name == "screened" else "gelu")
    return model.to(dev), lambda m, x, rf=False: m(x, D, sols, return_features=rf)


# ============================================================================ train / evaluate
def area_weighted_mse(D, pred, target):
    return (D["mass_w"].view(1, -1, 1) * (pred - target) ** 2).sum(1).mean(0).sum()


@torch.no_grad()
def evaluate(D, model, fwd, TX, TY, bs=50):
    model.eval()
    pred = torch.cat([fwd(model, TX[i:i + bs]) for i in range(0, TX.shape[0], bs)], 0)
    n_v = D["n_v"]; mass = D["mass"]; E = D["evecs"]
    band_r2, missed, leaked, mode_r2 = {}, {}, {}, np.zeros(n_v)
    err_mode_band = np.zeros((len(D["bands"]), n_v))     # E[(pred coef - true coef)^2] per output band, per mode
    var_mode = np.zeros(n_v)                             # E[true coef^2] of each mode (in its own band)
    for b, (name, a, e) in enumerate(D["bands"]):
        d = (D["mass_w"].view(1, -1) * (pred[:, :, b] - TY[:, :, b]) ** 2).sum(1)
        t = (D["mass_w"].view(1, -1) * TY[:, :, b] ** 2).sum(1)
        band_r2[name] = 100.0 * (1 - (d.mean() / t.mean()).item())
        pc = (pred[:, :, b] * mass.view(1, -1)) @ E; tc = (TY[:, :, b] * mass.view(1, -1)) @ E
        inb = torch.zeros(n_v, dtype=torch.bool, device=pc.device); inb[a:e] = True
        tot = (tc ** 2).sum(1).mean()
        missed[name] = 100.0 * (((pc - tc)[:, inb] ** 2).sum(1).mean() / tot).item()   # own modes, wrong amount
        leaked[name] = 100.0 * ((pc[:, ~inb] ** 2).sum(1).mean() / tot).item()         # other bands' modes let through
        err_mode_band[b] = ((pc - tc) ** 2).mean(0).cpu().numpy(); var_mode[a:e] = (tc[:, a:e] ** 2).mean(0).cpu().numpy()
        err_k = ((pc - tc)[:, a:e] ** 2).mean(0); var_k = (tc[:, a:e] ** 2).mean(0).clamp(min=1e-12)
        mode_r2[a:e] = (100.0 * (1 - err_k / var_k)).cpu().numpy()
    return band_r2, missed, leaked, mode_r2, err_mode_band, var_mode


class DivergenceGuard:
    """Identical for every model and shape; it does nothing on a run that trains normally.
    - a step whose loss is not finite, or above `spike` x the median of the last 200 losses, is skipped
      (no parameter update);
    - a step whose gradient is not finite is skipped;
    - if parameters become non-finite, or `max_skips` steps are skipped within 100 steps, the model and
      optimiser are restored to the last good snapshot (taken every `every` steps) and the learning-rate
      schedule is halved.
    Every intervention is counted and saved with the result, so it can be reported."""
    def __init__(self, model, opt, sched, every=100, spike=20.0, max_skips=5, log=print):
        import copy
        self.copy = copy; self.model, self.opt, self.sched = model, opt, sched
        self.every, self.spike, self.max_skips, self.log = every, spike, max_skips, log
        self.recent, self.skip_steps, self.events = [], [], {"skipped": 0, "rollbacks": 0, "lr_scale": 1.0, "log": []}
        self.snap = self._snapshot()
    def _snapshot(self):
        return (self.copy.deepcopy(self.model.state_dict()), self.copy.deepcopy(self.opt.state_dict()))
    def accept_loss(self, step, loss):
        v = loss.item()
        med = float(np.median(self.recent[-200:])) if len(self.recent) >= 20 else None
        if not np.isfinite(v) or (med is not None and v > self.spike * med):
            return self._skip(step, f"loss {v:.3g} (median {med})")
        return True
    def accept_grad(self, step, gnorm):
        if not torch.isfinite(gnorm):
            return self._skip(step, "non-finite gradient")
        return True
    def _skip(self, step, why):
        self.events["skipped"] += 1; self.skip_steps.append(step); self.events["log"].append((step, "skip", why))
        if len([s for s in self.skip_steps if s > step - 100]) >= self.max_skips:
            self.rollback(step, f"{self.max_skips} skipped steps within 100")
        return False
    def after_step(self, step, loss_value):
        if not all(torch.isfinite(p).all() for p in self.model.parameters()):
            self.rollback(step, "non-finite parameters"); return
        self.recent.append(loss_value)
        if (step + 1) % self.every == 0:
            self.snap = self._snapshot()
    def rollback(self, step, why):
        self.model.load_state_dict(self.snap[0]); self.opt.load_state_dict(self.snap[1])
        self.sched.base_lrs = [b * 0.5 for b in self.sched.base_lrs]; self.sched.eta_min *= 0.5
        for g in self.opt.param_groups: g["lr"] *= 0.5
        self.events["rollbacks"] += 1; self.events["lr_scale"] *= 0.5; self.skip_steps = []
        self.events["log"].append((step, "rollback", why))
        self.log(f"    !! step {step}: {why} -> restored last snapshot, learning rate x{self.events['lr_scale']}")
        if self.events["rollbacks"] > 6:
            raise RuntimeError("training keeps diverging after 6 rollbacks")


def is_valid_result(r):
    return r is not None and all(np.isfinite(v) for v in r["band_r2"].values())


def run(D, model_name, seed, steps=90_000 // 32, bs=32, lr=3e-3, log=print, log_every=250):
    TX, TY = sample_batch(D, 1000, torch.Generator(device=D["device"]).manual_seed(2026))   # fixed test set
    torch.manual_seed(seed)
    model, fwd = make_model(model_name, D)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
    guard = DivergenceGuard(model, opt, sched, log=log)
    gen = torch.Generator(device=D["device"]).manual_seed(seed + 100)
    t0 = time.time(); model.train(); losses, gnorms = [], []
    for step in range(steps):
        xb, yb = sample_batch(D, bs, gen)
        opt.zero_grad(); loss = area_weighted_mse(D, fwd(model, xb), yb)
        if guard.accept_loss(step, loss):
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            if guard.accept_grad(step, gn):
                opt.step(); losses.append(loss.item()); gnorms.append(gn.item())
                guard.after_step(step, loss.item())
        sched.step()
        if (step + 1) % log_every == 0:
            w = losses[-log_every:]
            log(f"  [{model_name} s{seed}] step {step+1}/{steps} loss mean {np.mean(w):.4f} max {np.max(w):.3g} | "
                f"grad norm before clip: median {np.median(gnorms[-log_every:]):.3g} max {np.max(gnorms[-log_every:]):.3g} | "
                f"skipped {guard.events['skipped']} rollbacks {guard.events['rollbacks']} ({time.time()-t0:.0f}s)")
    elapsed = time.time() - t0
    band_r2, missed, leaked, mode_r2, err_mb, var_m = evaluate(D, model, fwd, TX, TY)
    res = {"mesh": D["spec"], "model": model_name, "seed": seed, "steps": steps, "train_sec": elapsed,
           "n_params": sum(p.numel() for p in model.parameters()), "band_r2": band_r2, "missed": missed,
           "leaked": leaked, "mode_r2": mode_r2.tolist(),
           "err_mode_band": np.round(err_mb, 8).tolist(), "var_mode": np.round(var_m, 8).tolist(), "loss_curve": losses[::10],
           "grad_norm_curve": gnorms[::10], "guard": guard.events,
           "bands": [{"name": n, "start": int(a), "end": int(e - 1), "lam_min": float(D["evals_np"][a]),
                      "lam_max": float(D["evals_np"][e - 1])} for n, a, e in D["bands"]]}
    if not is_valid_result(res):
        raise RuntimeError(f"{model_name} seed {seed}: evaluation is not finite, result NOT saved")
    return res, model


def band_edges(D):
    ev = D["evals_np"]
    return [0.5 * (ev[b - 1] + ev[b]) for (_, a, b) in D["bands"][:-1]]
