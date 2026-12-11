# poisson-extension

Experiments around PoissonNet (Maesumi et al., SIGGRAPH Asia 2025), done for the MVA Geometric Deep Learning course.
We start from a plain question, whether PoissonNet beats DiffusionNet on a real segmentation task at equal training
budget, and then look at what it can and cannot do with frequencies, using a filtering task where the ground truth is
exact. That leads to a small change, a screened Poisson solve, which we test on harder band splits and on shapes the
network never saw. The last section is about work in progress: letting disconnected parts of a mesh talk to each other.

1. [RNA segmentation: DiffusionNet against PoissonNet](#rna-segmentation-diffusionnet-against-poissonnet)
2. [The band-split benchmark](#the-band-split-benchmark)
3. [Screened PoissonNet](#screened-poissonnet)
4. [More bands](#more-bands)
5. [Generalising to unseen shapes](#generalising-to-unseen-shapes)
6. [Next: attention between components](#next-attention-between-components)
7. [Using the blocks in your own code](#using-the-blocks-in-your-own-code)
8. [Repository layout and how to run it](#repository-layout-and-how-to-run-it)

## RNA segmentation: DiffusionNet against PoissonNet

The RNA dataset of Poulenard et al. is the segmentation benchmark used in both the DiffusionNet and the PoissonNet
papers: 683 molecular surface meshes, with one of 259 labels on every vertex. We train both networks with exactly the same
protocol: HKS inputs, AdamW (learning rate 1e-3), cosine schedule, 40 epochs, one mesh per step, the official split, and
the model picked on a 10% validation set held out of the training meshes.

| model | parameters | test accuracy | area-weighted | training time (Colab GPU) |
|---|---|---|---|---|
| DiffusionNet, K = 128 | 496k | 83.6% | 86.0% | 10 min |
| PoissonNet (official) | 893k | **85.0%** | **87.5%** | 96 min |

Test accuracy during training:

| epoch | 10 | 15 | 20 | 25 | 30 | 35 | 40 |
|---|---|---|---|---|---|---|---|
| DiffusionNet | 78.2 | 78.7 | 80.4 | 81.3 | 82.6 | 83.1 | 83.6 |
| PoissonNet | 78.1 | 80.7 | 81.2 | 83.0 | 84.4 | 84.7 | 85.1 |

For the same number of epochs PoissonNet ends 1.4 points higher, and it is ahead at every checkpoint from epoch 15 on.
Two things keep this from being the whole story: DiffusionNet's accuracy was still rising slowly at epoch 40, and one
PoissonNet epoch costs about ten DiffusionNet epochs on our GPU, because every block factorises a sparse system per
mesh. One seed each.

Running the official code on RNA needed one fix. Many RNA meshes contain vertices that belong to no triangle (1,689 of
15,675 in `4WCE_Y`). With `inner_prod_features=True` the official `faces_to_vertices` divides by a zero weight there and
the loss becomes NaN. We patch that one function so these vertices get zero gradient features; nothing else changes.

The screened variant described below is running on RNA now. An earlier version of it (with the official GELU
nonlinearity, see below) was at 79.7% after 10 of the 40 epochs, against 78.1% for the official model at the same
point. The notebook is `notebooks/2_rna_segmentation.ipynb` and the results file is `results/rna/`.

## The band-split benchmark

The paper's Fig. 4 shows that PoissonNet's features keep energy at high frequencies where DiffusionNet's fade out. That
says the network can produce detail, not that it can choose which frequencies to keep. To test that, we built a task
with an exact answer.

A mesh's non-constant Laplace–Beltrami modes are split into four bands at the largest eigenvalue gaps near modes 35,
120 and 500: Low, Mid, High-1 and High-2. Each example draws Gaussian coefficients in every band, rescales each band to
the same energy and sums them. The network sees that single scalar signal and has to output its four band components.
The eigenvectors are only used to build the targets; the networks never see them. The score of a band is
`R² = 1 − E‖ŷ − y‖²_M / E‖y‖²_M` on 1,000 held-out signals. A model that looks at one vertex at a time can do no better
than predicting s/4 in every band, which scores exactly 25%.

All models have width 64 and 4 blocks, and are trained for 2,812 steps of batch 32 (AdamW, learning rate 3e-3, cosine
schedule). We use a deformed icosphere and three real scans, the XYZ RGB dragon, Lucy and the armadillo, all decimated
to exactly 2,562 vertices and 5,120 faces (genus 0, the icosphere's numbers) and rescaled to area 4π, so the shape is the
only thing that changes.

R² (%), mean ± standard deviation over 3 seeds:

| shape | model | Low | Mid | High-1 | High-2 |
|---|---|---|---|---|---|
| icosphere | PoissonNet (official) | 79.1 ± 0.1 | 56.0 ± 0.3 | 69.1 ± 0.2 | 86.4 ± 0.2 |
| icosphere | DiffusionNet, K = 64 | 97.5 ± 0.1 | 90.2 ± 0.0 | 56.4 ± 0.4 | 60.4 ± 0.5 |
| icosphere | DiffusionNet, K = 128 | 97.0 ± 0.0 | 94.5 ± 0.0 | 79.6 ± 0.6 | 81.6 ± 0.7 |
| dragon | PoissonNet (official) | 72.9 ± 0.1 | 46.6 ± 0.0 | 60.7 ± 0.1 | 80.5 ± 0.2 |
| dragon | DiffusionNet, K = 64 | 97.5 ± 0.2 | 82.6 ± 0.4 | 50.3 ± 0.0 | 56.4 ± 0.0 |
| dragon | DiffusionNet, K = 128 | 97.0 ± 0.1 | 95.7 ± 0.0 | 75.3 ± 0.6 | 76.5 ± 0.6 |
| Lucy | PoissonNet (official) | 75.9 ± 0.1 | 50.1 ± 0.1 | 60.8 ± 0.1 | 81.7 ± 0.1 |
| Lucy | DiffusionNet, K = 64 | 97.9 ± 0.0 | 87.0 ± 0.1 | 53.3 ± 0.3 | 58.4 ± 0.3 |
| Lucy | DiffusionNet, K = 128 | 97.6 ± 0.2 | 96.5 ± 0.2 | 75.9 ± 1.1 | 76.9 ± 1.1 |

What we take from it:

- The official PoissonNet is weakest on Mid on every shape, and the real scans make every band worse, not better. The
  Mid dip is not an artefact of the icosphere being too easy.
- Its errors sit near the band boundaries. For a mode whose eigenvalue is within 0.05 decades of a cut-off, only about
  36% of its energy ends up in the right output; more than half a decade away, 87–93% does. The profile is the same on
  all three shapes. Mid and High-1 lie between two cut-offs less than a factor 4 apart, so most of their modes are in
  that zone.
- Against DiffusionNet with K = 64, PoissonNet wins both high bands on every shape (by 8 to 13 points on High-1 and 23
  to 26 on High-2) and loses Low and Mid, where the truncated basis gives DiffusionNet an exact low-pass.
- The loss weighting is not the cause. Every band has the same energy in every example, so a Mid mode carries about 25
  times the loss weight of a High-2 mode.

Error splits, the per-mode table and the figure are in `results/band_benchmark/`.

## Screened PoissonNet

DiffusionNet has an explicit low-pass filter, `exp(−λt)` on each eigenvector. The Poisson solve has none: on a gradient
field `f = ∇s` it returns `s`, so it multiplies every frequency by 1. Adding a screening term changes that:

```
(L + α M) u = Gᵀ M_F f     ⇒     on f = ∇s, each mode is multiplied by λ / (λ + α)
```

which is a high-pass with its knee at λ ≈ α. The block splits its channels into four groups and solves each with its
own α. The MLP after the solve sees all four outputs, so it can subtract one high-pass from another and build
band-passes. Everything else is the official block.

![Screened PoissonNet block](docs/figures/screened_block.png)

On the dragon, with α = 1, 10, 100, 1000 and 3 seeds, the screened model gets 97.0 / 93.2 / 91.7 / 96.2 on the four
bands, against 72.9 / 46.6 / 60.7 / 80.5 for the official model, without computing any eigenvectors. A grid spaced by
factors of 10 is enough: neighbouring filters overlap, so their differences are usable band-passes. We also tried to
learn α (the exact gradient `∂ℓ/∂α = −aᵀ M u` comes for free from the adjoint solve of the backward pass). It did not
help: from a bad start such as α = 2, 4, 8, 16, the learned values stayed below 50 and two of them merged near 12, well
below the first band edge (λ ≈ 35). These runs are in `notebooks/3_learned_alpha_icosphere.ipynb`.

**Length nonlinearity.** The paper writes the nonlinearity of the complex MLP as `σ(|z| + b) z/|z|`, but the official
code uses `GELU(|z| + b) z/|z|`, which is unbounded. That difference turned out to matter when training on one shape and
testing on another (see below), so the `screened` model in `bandbench.py` now uses the sigmoid, as in the paper. The
model used for the band tables in this section and the next is the earlier one with GELU, available as
`screened_gelu`.

## More bands

Does the same four-α grid still separate finer splits? We cut the dragon's spectrum into 5 and 6 bands (cuts at the
largest eigenvalue gap near modes 25, 76, 230, 700 and 25, 58, 132, 305, 700) and changed nothing else. Mean band R²
over 3 seeds:

| model | 4 bands | 5 bands | 6 bands |
|---|---|---|---|
| screened PoissonNet, α = 1, 10, 100, 1000 | 94.5 | 93.1 | 90.4 |
| DiffusionNet, K = 128 | – | 76.9 | 75.8 |
| DiffusionNet, K = 64 | – | 65.3 | 61.6 |

With 6 bands the screened model stays at 87.6 or above on every band. DiffusionNet does well up to roughly its basis size
and then drops: with 6 bands one cut falls at mode 127, and K = 128 gets 93.4 on the band below it and 46 two bands
higher. A least-squares estimate of what polynomials of the four filter responses can separate (`scripts/capacity.py`)
predicted 85.8 for 6 bands; the trained networks do better on every band. Per-band tables and run files are in
`results/more_bands/`.

## Generalising to unseen shapes

So far every model was trained and tested on the same mesh. Here we train on some shapes and test on others, with 6
bands cut at the same eigenvalues on every shape (the dragon's cuts, λ ≈ 26 / 52 / 117 / 270 / 533). The dragon's test
set is the one of the dragon-trained runs, so those runs serve as the reference.

**Train on the icosphere, Lucy and the armadillo, test on the dragon.** Each step picks one training shape and draws a
batch with its own operators, for the same total number of steps as before. Mean band R² (2 seeds for the screened
model, 3 for DiffusionNet):

| model | trained on the dragon | trained on the other three, tested on the dragon |
|---|---|---|
| screened PoissonNet (GELU) | 90.4 | 89.8 |
| DiffusionNet, K = 128 | 75.8 | 74.1 |
| DiffusionNet, K = 64 | 61.6 | 60.9 |

All three models lose less than 2 points on a shape they never saw, and the ranking does not change.

**Train on the icosphere alone, test on the three scans.** This is the harder case: one very regular mesh in
training, three irregular scans at test time. With the GELU nonlinearity the screened model scored 90.9 on the
icosphere and then blew up on the scans (−129 on the dragon, −353 on the armadillo, −6,599 on Lucy). The cause is the
input range. The input signals have the same distribution on every shape, but their largest face gradient is 156 on the icosphere but 520, 600 and 1,241 on the
dragon, the armadillo and Lucy, because the scans have much smaller triangles. GELU passes those values through
unchanged and the modulation multiplies them, so a few faces produce huge spikes. The sigmoid bounds every hidden
complex feature to length 1, whatever the mesh. With it:

| model | icosphere (seen) | dragon | Lucy | armadillo |
|---|---|---|---|---|
| screened PoissonNet (sigmoid), 4 seeds | 89.2 | 85.6 | 85.1 | 85.2 |
| DiffusionNet, K = 128, 6 seeds | 77.2 | 71.8 | 72.8 | 73.0 |
| DiffusionNet, K = 64, 6 seeds | 67.4 | 58.7 | 62.5 | 62.8 |

Trained on a sphere only, the screened model loses about 4 points on the scans and stays more than 12 points above
DiffusionNet with K = 128 on each of them. Per-band tables are in `results/cross_shape/tables.md`. The remaining
screened seeds are still running.

## Next: attention between components

The Laplacian of a mesh made of several pieces is block diagonal, so a Poisson solve never moves information from one
piece to another. The official block subtracts one global mean from `u`, which leaks a single number per channel across
pieces, and that is all. For segmentation of objects in several parts, where the label of a piece can depend on what
the other pieces are, this is a real limitation, and the paper lists it as one.

We are testing a small module inside every block, between the solve and the update:

![PoissonNet block with component attention](docs/figures/component_attention_block.png)

1. subtract the mean of `u` on each component instead of the global one, so the block itself leaks nothing;
2. summarise each component as one token, `z_c = Σ_{i∈c} m_i φ([u_i, hks_i])`, with a small MLP `φ` shared by all
   vertices and `m_i` the vertex area. This is a DeepSets encoder: it does not depend on the vertex order or the mesh
   resolution;
3. run one transformer layer over the tokens, without positional encoding. This is the only place where components
   exchange anything;
4. give each vertex its component's new token back through `ũ_i = u_i + ψ([u_i, z'_c(i)])`. `ψ` starts at zero, so a
   freshly initialised model is exactly PoissonNet.

As an alternative encoder we also try spectral tokens: project `u` on the first K eigenfunctions of each component's
own Laplacian and feed the absolute coefficients to an MLP. That gives a low-frequency description of each piece,
at the cost of an eigendecomposition per component and a sign and rotation ambiguity inside repeated eigenvalues.

As it stands the exchange is between whole components, not regions: every vertex of a piece receives the same message.
That fits tasks where what matters is which other pieces exist. For contact or placement between parts, the natural
extensions are several soft tokens per component or attention from each vertex to the other components' tokens.

Two tests are set up. The first is a sanity check on two disconnected spheres, where the target on each sphere is a
smooth pattern multiplied by a number that only exists on the other sphere, so any model without a channel between
components scores R² ≈ 0 (`notebooks/1_band_benchmark.ipynb`, last section). The second is RNA. 38% of the RNA meshes
have more than one surface component (at most 6), but the extra pieces are small, about 1.5% of the vertices, and
about 2% of the vertices belong to no triangle at all, so the Poisson solve never reaches them. With attention, those
vertices read the token of the nearest component. We expect a gain of a point or two at most, so the RNA notebook also
reports the accuracy separately on the largest component, the other components and the isolated vertices, where an
effect should show first. The screened model with and without attention is training now, followed by the official
model with and without it.

## Using the blocks in your own code

`poisson_extension/poissonnet_extension.py` packages the two models as ordinary PyTorch modules. Build the mesh
operators once per mesh, then call the network on per-vertex features of shape `(B, V, c_in)` or `(V, c_in)`:

```python
from poisson_extension import poissonnet_extension as poissonnet_ext

ops = poissonnet_ext.MeshOperators(V, F, device="cuda")      # gradient, mass, components, HKS, factorisations

# screened PoissonNet: alphas=None gives 1, 10, 100, 1000; alphas=[] gives the plain (official) solve
net = poissonnet_ext.ScreenedPoissonNet(c_in=16, c_out=259, width=128, alphas=None, length_act="sigmoid")
logits = net(x, ops)

# the same network with attention between connected components (attention=False keeps the components apart)
net = poissonnet_ext.ComponentAttentionPoissonNet(c_in=16, c_out=259, width=128, attention=True, d_token=64)
logits = net(x, ops)
```

`length_act="gelu"` and `alphas=[]` together give back the official PoissonNet exactly. Each value of `alphas` gets its
own group of `width / len(alphas)` channels, so `width` has to be divisible by the number of values. The factorisations
are cached in `ops` per set of `alphas`, so a mesh is factorised once however many epochs you run. Vertices that belong
to no triangle are allowed: they get zero gradient features and, with attention, read the token of the nearest
component. `scripts/smoke_test_extension.py` checks all of this on CPU in a few seconds: equality with the official
block, a forward and backward pass, attention starting as the identity, and no information crossing components unless
attention is on.

## Repository layout and how to run it

```
poisson_extension/   poissonnet_extension.py (the importable models), bandbench.py (benchmark, models,
                     training), powerexp.py, analysis.py
notebooks/           1_band_benchmark.ipynb       band benchmark, more bands, cross-shape runs,
                                                  two-sphere attention test
                     2_rna_segmentation.ipynb     RNA: DiffusionNet, official and screened PoissonNet,
                                                  component attention
                     3_learned_alpha_icosphere.ipynb   learned screening values on the icosphere
scripts/             capacity.py, prepare_meshes.py, summarize_band_runs.py, smoke_test_extension.py
results/             band_benchmark/, more_bands/, cross_shape/, power_seed0/, rna/
meshes/              the three decimated scans (2,562 vertices)
docs/                report, slides and talk script (PDF and LaTeX), figures/ with the block diagrams
```

The notebooks run on Colab with a GPU. They save every finished run to Google Drive and skip it on restart, so a
disconnect only loses the run in progress. Approximate times per band-benchmark run on an L4: 20 minutes for PoissonNet,
4 for DiffusionNet. An RNA run takes about 1.5 hours for the official PoissonNet and 4.5 hours for the screened one.

The code needs the official PoissonNet repository on the Python path (its blocks are reused unchanged), plus `torch`,
`cholespy`, `libigl`, `trimesh`, `scipy` and `matplotlib`:

```
git clone https://github.com/ArmanMaesumi/poissonnet.git
pip install torch cholespy libigl trimesh scipy matplotlib
export PYTHONPATH=$PWD/poissonnet:$PWD
```

```python
import torch
from poisson_extension import bandbench as bb
D = bb.build("meshes/dragon_2562.obj", torch.device("cuda"))
result, model = bb.run(D, "screened", seed=0)   # official, screened, screened_gelu, dn64, dn128, mlp
```

`scripts/summarize_band_runs.py` rebuilds the tables and the figure from the run files, and `scripts/prepare_meshes.py`
decimates a scan. The block diagrams are drawn in TikZ from `docs/figures/src/`.

Training goes through a guard that is the same for every model: it skips a step whose loss or gradient is not finite,
or whose loss is over 20 times the recent median, and if the weights themselves become non-finite it reloads the last
snapshot and halves the learning rate. We added it after one official PoissonNet run on the dragon diverged at step
1,750 (a rerun with the same seed did not). Each run file records the guard's interventions; across the reported runs
it fired once in 67 runs, skipping one step.

## Notes

- The sparse PoissonNet used in the band benchmark gives the same outputs as the unmodified official model with a dense
  gradient operator, to 2e-6.
- Seeds change the initialisation and the training signals; the test sets are fixed. The standard deviations measure
  training variability only.
- `docs/teaser.png`, `docs/teaser_repose.png` and `docs/fig4_power.png` are figures from the PoissonNet paper, used in
  the talk.
- Meshes: the dragon, Lucy and the armadillo come from the copies in
  [alecjacobson/common-3d-test-models](https://github.com/alecjacobson/common-3d-test-models). The originals are from the
  Stanford 3D Scanning Repository (Lucy, armadillo) and XYZ RGB Inc. (dragon), and their usage terms apply.
- DiffusionNet is the version from the course's TD4 notebook (Sharp et al., 2022), used without dropout.
