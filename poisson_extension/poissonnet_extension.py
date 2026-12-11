"""PoissonNet extensions as ready-to-use modules.

    from poisson_extension import poissonnet_extension as poissonnet_ext

    ops = poissonnet_ext.MeshOperators(V, F, device)              # once per mesh
    net = poissonnet_ext.ScreenedPoissonNet(c_in=16, c_out=8)      # alphas 1, 10, 100, 1000, sigmoid
    y = net(x, ops)                                                # x: (B, V, c_in) or (V, c_in)

    net = poissonnet_ext.ComponentAttentionPoissonNet(c_in=16, c_out=8)   # + attention between components

Classes
    MeshOperators                  operators of one triangle mesh: intrinsic face gradient, mass, components,
                                   heat kernel signature, and a cache of Cholesky factorisations.
    ScreenedPoissonNet             the official PoissonNet with
                                     alphas       None -> (1, 10, 100, 1000); [] -> no screening (official
                                                  L + 1e-6 I solve); otherwise one solve (L + alpha M) per value,
                                                  each on its own group of width/len(alphas) channels
                                     length_act   "sigmoid" (as in the paper, bounded) or "gelu" (official code)
    ComponentAttentionPoissonNet   ScreenedPoissonNet whose blocks remove the mean of u on each connected
                                   component (instead of one global mean) and, if attention=True, let the
                                   components exchange information through one token each:
                                     z_c  = sum_{i in c} m_i phi([u_i, hks_i])
                                     z'   = transformer layer over the tokens (no positional encoding)
                                     u_i <- u_i + psi([u_i, z'_c(i)])          psi starts at 0
                                   then the usual update of the block.

The official PoissonNet repository (https://github.com/ArmanMaesumi/poissonnet) must be on the Python path;
its blocks are reused unchanged. Solves use cholespy, on CPU or GPU.
"""
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
from scipy.sparse.csgraph import connected_components

from .bandbench import SparsePoissonBlock, SparsePoissonNet, build_solver, Solve, sparse_mm_batched, _sp2t
from networks.common import vertices_to_faces

DEFAULT_ALPHAS = (1.0, 10.0, 100.0, 1000.0)
OFFICIAL_EPS = 1e-6


# ============================================================================ mesh operators
class MeshOperators:
    """Everything a PoissonNet forward pass needs for one mesh. Build it once per mesh and reuse it.

    V (n, 3) float, F (f, 3) int. Vertices that belong to no triangle are allowed: they get zero gradient
    features, take no part in the solve's right-hand side, and read the token of the nearest component.
    n_hks: number of heat-kernel-signature channels (used by component attention); 0 skips the eigensolve.
    """

    def __init__(self, V, F, device="cpu", n_hks=16, hks_modes=128):
        V = np.asarray(V, np.float64); F = np.asarray(F, np.int64)
        self.device = torch.device(device)
        n_v, n_f = len(V), len(F)
        self.n_v, self.n_f = n_v, n_f

        # intrinsic face gradient, interleaved (2F, V) as in the official code, and L = G^T M_F G
        v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        cr = np.cross(v1 - v0, v2 - v0); dbl = np.linalg.norm(cr, axis=1).clip(min=1e-12)
        fa = 0.5 * dbl; nf = cr / dbl[:, None]
        e1 = (v1 - v0) / np.linalg.norm(v1 - v0, axis=1, keepdims=True).clip(min=1e-12); e2 = np.cross(nf, e1)
        g = [np.cross(nf, v2 - v1) / dbl[:, None], np.cross(nf, v0 - v2) / dbl[:, None], np.cross(nf, v1 - v0) / dbl[:, None]]
        rows = np.repeat(np.arange(n_f), 3)
        G_re = sp.coo_matrix((np.stack([np.sum(x * e1, 1) for x in g], 1).ravel(), (rows, F.ravel())), shape=(n_f, n_v)).tocsr()
        G_im = sp.coo_matrix((np.stack([np.sum(x * e2, 1) for x in g], 1).ravel(), (rows, F.ravel())), shape=(n_f, n_v)).tocsr()
        self.L = (G_re.T @ sp.diags(fa) @ G_re + G_im.T @ sp.diags(fa) @ G_im).tocsc()
        perm = np.empty(2 * n_f, dtype=np.int64); perm[0::2] = np.arange(n_f); perm[1::2] = n_f + np.arange(n_f)
        G = sp.vstack([G_re, G_im]).tocsr()[perm]

        # lumped mass (one third of the incident face areas); isolated vertices get a tiny mass
        mass = np.bincount(F.ravel(), weights=np.repeat(fa / 3.0, 3), minlength=n_v)
        used = np.zeros(n_v, bool); used[F.ravel()] = True
        mass[~used] = 1e-8 * fa.mean()
        self.M_diag = mass

        # connected components of the surface; isolated vertices take the nearest surface vertex's component
        adj = sp.coo_matrix((np.ones(3 * n_f), (F.ravel(), np.roll(F, 1, 1).ravel())), shape=(n_v, n_v))
        _, lab = connected_components(adj, directed=False)
        ids = np.unique(lab[used]); remap = -np.ones(lab.max() + 1, np.int64); remap[ids] = np.arange(len(ids))
        comp = remap[lab]
        if (~used).any():
            from scipy.spatial import cKDTree
            _, nn_idx = cKDTree(V[used]).query(V[~used])
            comp[~used] = comp[used][nn_idx]
        self.n_components = len(ids)
        self.used = used

        t = lambda a: torch.tensor(a, dtype=torch.float32, device=self.device)
        self.D = dict(G_int=_sp2t(G, self.device), G_int_T=_sp2t(G.T.tocsr(), self.device),
                      M_int=t(np.repeat(fa, 2)).unsqueeze(0), faces=torch.tensor(F, dtype=torch.long, device=self.device),
                      mass=t(mass))
        self.comp = torch.tensor(comp, dtype=torch.long, device=self.device)
        self.pool = torch.tensor(np.where(used, comp, self.n_components), dtype=torch.long, device=self.device)
        self.comp_area = torch.zeros(self.n_components, device=self.device).index_add_(0, self.comp, self.D["mass"])
        self.hks = t(self._hks(n_hks, hks_modes)) if n_hks else None
        self._solvers = {}

    def _hks(self, n_hks, k):
        """Heat kernel signature at n_hks log-spaced times, from the k lowest modes of (L, M), standardised."""
        from scipy.sparse.linalg import eigsh
        idx = np.where(self.used)[0]
        L = self.L[idx][:, idx]; M = sp.diags(self.M_diag[idx])
        k = min(k, len(idx) - 2)
        ev, U = eigsh(L, k=k, M=M, sigma=-1e-8, which="LM")
        ev = np.clip(ev, 0, None); lam = max(ev[ev > 1e-8].min() if (ev > 1e-8).any() else 1.0, 1e-8)
        ts = np.logspace(np.log10(4 * np.log(10) / ev.max()), np.log10(4 * np.log(10) / lam), n_hks)
        h = np.log(np.stack([(np.exp(-ev * s)[None, :] * U ** 2).sum(1) for s in ts], 1).clip(min=1e-30))
        h = (h - h.mean(0)) / h.std(0).clip(min=1e-8)
        out = np.zeros((self.n_v, n_hks)); out[idx] = h
        return out

    def solvers(self, alphas):
        """Factorisations for (L + alpha M), one per alpha; alphas == () gives the official L + 1e-6 I."""
        key = tuple(float(a) for a in alphas)
        if key not in self._solvers:
            if key:
                mats = [self.L + a * sp.diags(self.M_diag) for a in key]
            else:
                mats = [self.L + OFFICIAL_EPS * sp.eye(self.n_v)]
            self._solvers[key] = [build_solver(A, self.device) for A in mats]
        return self._solvers[key]


# ============================================================================ blocks
def _mlp(sizes):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(nn.GELU())
    return nn.Sequential(*layers)


class ComponentAttention(nn.Module):
    """One token per connected component, a transformer layer across the tokens, and a zero-initialised
    decoder that adds the component's new token back to every one of its vertices."""

    def __init__(self, C, n_pos, d=64, heads=4):
        super().__init__()
        self.phi = _mlp([C + n_pos, d, d])
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ffn = _mlp([d, 2 * d, d])
        self.psi = _mlp([C + d, C, C])
        nn.init.zeros_(self.psi[-1].weight); nn.init.zeros_(self.psi[-1].bias)

    def forward(self, u, ops):
        B, _, C = u.shape; m = ops.n_components
        feats = u if ops.hks is None else torch.cat([u, ops.hks.expand(B, -1, -1)], -1)
        f = self.phi(feats) * ops.D["mass"].view(1, -1, 1)
        z = u.new_zeros(B, m + 1, f.shape[-1]).index_add_(1, ops.pool, f)[:, :m]   # isolated vertices left out
        h = self.n1(z); z = z + self.attn(h, h, h, need_weights=False)[0]
        z = z + self.ffn(self.n2(z))
        return u + self.psi(torch.cat([u, z[:, ops.comp]], -1))


class _ExtPoissonBlock(SparsePoissonBlock):
    """The official block (via SparsePoissonBlock): gradient, edit, one solve per channel group, mean removal,
    vertex-MLP update. per_component=True removes the mean on each component; an optional comp_attn submodule acts on u before the update."""
    per_component = False

    def forward(self, x_in, ops, solvers):
        D = ops.D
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
        if self.per_component:
            mu = u.new_zeros(B, ops.n_components, C).index_add_(1, ops.comp, u * vm)
            u = u - (mu / ops.comp_area.view(1, -1, 1))[:, ops.comp]
        else:
            u = u - (u * vm).sum(1, keepdim=True) / vm.sum(1, keepdim=True)
        mixer = self._modules.get("comp_attn")
        if mixer is not None:
            u = mixer(u, ops)
        return self.vert_mlp(x_in, u, None, extra_features=None, mass=None)


# ============================================================================ networks
class ScreenedPoissonNet(SparsePoissonNet):
    """PoissonNet with screened solves and a choice of length nonlinearity.

    alphas      None -> (1, 10, 100, 1000); [] or () -> no screening (official solve); else the given values.
                width must be divisible by the number of solves.
    length_act  "sigmoid" (default) or "gelu" (the official code).
    config      passed to the official PoissonNet (default {"cmlp_modulate": True}).
    """

    def __init__(self, c_in, c_out, width=64, n_blocks=4, alphas=None, length_act="sigmoid", config=None):
        self.alphas = tuple(DEFAULT_ALPHAS if alphas is None else (float(a) for a in alphas))
        n_solves = max(len(self.alphas), 1)
        if width % n_solves:
            raise ValueError(f"width {width} is not divisible by the number of solves {n_solves}")
        super().__init__(c_in, c_out, C_width=width, n_blocks=n_blocks, config=config, length_act=length_act)
        for blk in self.blocks:
            blk.__class__ = _ExtPoissonBlock

    def forward(self, x, ops, return_features=False):
        squeeze = x.dim() == 2
        if squeeze:
            x = x.unsqueeze(0)
        sols = ops.solvers(self.alphas)
        h = self.proj_in(x)
        for b in self.blocks:
            h = b(h, ops, sols)
        y = self.head(h)
        if squeeze:
            y, h = y[0], h[0]
        return (y, h) if return_features else y


class ComponentAttentionPoissonNet(ScreenedPoissonNet):
    """ScreenedPoissonNet whose blocks remove the mean of u per connected component and, with attention=True,
    exchange one token per component (DeepSets encoder on [u, hks], transformer layer, zero-initialised decoder).
    With attention=False the components are fully independent. Needs MeshOperators built with n_hks > 0 to use
    the heat kernel signature as position (n_hks must match), or n_hks=0 for tokens made from u alone."""

    def __init__(self, c_in, c_out, width=64, n_blocks=4, alphas=None, length_act="sigmoid", config=None,
                 attention=True, d_token=64, heads=4, n_hks=16):
        super().__init__(c_in, c_out, width=width, n_blocks=n_blocks, alphas=alphas, length_act=length_act, config=config)
        self.n_hks = n_hks
        for blk in self.blocks:
            blk.per_component = True
            if attention:
                blk.comp_attn = ComponentAttention(width, n_hks, d=d_token, heads=heads)

    def forward(self, x, ops, return_features=False):
        n = 0 if ops.hks is None else ops.hks.shape[1]
        if n != self.n_hks:
            raise ValueError(f"model expects n_hks={self.n_hks}, mesh operators have {n}")
        return super().forward(x, ops, return_features)
