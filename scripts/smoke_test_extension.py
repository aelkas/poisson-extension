"""Quick CPU check of poisson_extension.poissonnet_extension (a few seconds).

Run from the repository root, with the official PoissonNet repository on the Python path:
    PYTHONPATH=/path/to/poissonnet:. python scripts/smoke_test_extension.py
"""
import numpy as np
import torch
import trimesh

from poisson_extension import bandbench as bb
from poisson_extension import poissonnet_extension as poissonnet_ext

torch.manual_seed(0)


def two_spheres(subdiv=2):
    Vs, Fs, off = [], [], 0
    for r, x in [(1.0, 0.0), (0.7, 3.0)]:
        s = trimesh.creation.icosphere(subdivisions=subdiv, radius=r)
        V = np.asarray(s.vertices, float); V[:, 0] += x
        Vs.append(V); Fs.append(np.asarray(s.faces) + off); off += len(V)
    V = np.vstack(Vs + [np.array([[0.0, 0.0, 1.5]])])        # plus one vertex that belongs to no triangle
    return V, np.vstack(Fs)


V, F = two_spheres()
ops = poissonnet_ext.MeshOperators(V, F, "cpu", n_hks=16)
A = ops.comp == 0
print(f"mesh: {ops.n_v} vertices, {ops.n_components} components, isolated vertices: {int((~ops.used).sum())}")
assert ops.n_components == 2
x = torch.randn(2, ops.n_v, 3)

# 1. alphas=[] and GELU is the official PoissonNet (bandbench's sparse port, itself checked against the official code)
ext = poissonnet_ext.ScreenedPoissonNet(3, 5, width=32, n_blocks=2, alphas=[], length_act="gelu")
ref = bb.SparsePoissonNet(3, 5, C_width=32, n_blocks=2, length_act="gelu")
ref.load_state_dict(ext.state_dict())
with torch.no_grad():
    diff = (ext(x, ops) - ref(x, ops.D, ops.solvers(()))).abs().max().item()
print(f"alphas=[] + gelu vs official block: max |diff| = {diff:.1e}")
assert diff < 1e-5

# 2. default: four screened solves and the sigmoid length nonlinearity; forward, backward, unbatched input
net = poissonnet_ext.ScreenedPoissonNet(3, 5, width=32, n_blocks=2)
assert net.alphas == (1.0, 10.0, 100.0, 1000.0)
assert any(type(m).__name__ == "SigmoidComplexLayer" for m in net.modules())
y = net(x, ops); y.square().mean().backward()
assert y.shape == (2, ops.n_v, 5) and all(p.grad is not None for p in net.parameters() if p.requires_grad)
assert net(x[0], ops).shape == (ops.n_v, 5)
print("default screened model: forward, backward and unbatched input ok")

# 3. component attention: starts as the per-component model, and is the only path between components
def leak(model):
    """How much the output on sphere A moves when the input on sphere B changes."""
    xb = x.clone(); xb[:, ~A] += torch.randn_like(xb[:, ~A])
    with torch.no_grad():
        return (model(x, ops)[:, A] - model(xb, ops)[:, A]).abs().max().item()

iso = poissonnet_ext.ComponentAttentionPoissonNet(3, 5, width=32, n_blocks=2, attention=False)
att = poissonnet_ext.ComponentAttentionPoissonNet(3, 5, width=32, n_blocks=2, attention=True)
att.load_state_dict(iso.state_dict(), strict=False)
with torch.no_grad():
    d0 = (att(x, ops) - iso(x, ops)).abs().max().item()
print(f"attention at init vs no attention: max |diff| = {d0:.1e}")
assert d0 < 1e-6
for blk in att.blocks:                                       # give the decoder non-zero weights
    torch.nn.init.normal_(blk.comp_attn.psi[-1].weight, std=1.0)
l_off, l_iso, l_att = leak(net), leak(iso), leak(att)
print(f"A's output change when B's input changes: screened {l_off:.1e} (global mean), "
      f"per-component {l_iso:.1e}, attention {l_att:.1e}")
assert l_iso == 0.0 and l_att > l_off > 0.0

# 4. argument checks
for bad in [dict(width=30), dict(alphas=[1, 10, 100])]:
    try:
        poissonnet_ext.ScreenedPoissonNet(3, 5, **{"width": 32, **bad}); raise AssertionError(bad)
    except ValueError:
        pass
print("all checks passed")
