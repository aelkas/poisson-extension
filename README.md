# poisson-extension

Experiments around PoissonNet (Maesumi et al., SIGGRAPH Asia 2025), done for the MVA Geometric Deep Learning course.
Two questions drive the code here:

1. Can PoissonNet select frequencies, or does it only keep them? We test it with a band-split filtering task whose
   ground truth is exact. DiffusionNet serves as the reference.
2. Does a screened Poisson solve fix what we find? It replaces `L u = div f` by `(L + αM) u = div f`, with a few fixed
   values of α.

## The band-split benchmark

A mesh's non-constant Laplace–Beltrami modes are split into four bands at the largest eigenvalue gaps near modes
35, 120 and 500: Low, Mid, High-1 and High-2. Each example draws Gaussian coefficients in every band, rescales each
band to the same energy and sums them. The network sees that single scalar signal and has to output its four band
components. The networks never see the eigenvectors; they are only used to build the targets. The score of a band is
`R² = 1 − E‖ŷ − y‖²_M / E‖y‖²_M` on 1,000 held-out signals. A model that only looks at one vertex at a time can do no
better than predicting s/4 in every band, which scores exactly 25%.

All models have width 64 and 4 blocks, and are trained for 2,812 steps of batch 32 (AdamW, learning rate 3e-3,
cosine schedule).

We ran it on the deformed icosphere from our first experiments and on two real scans: the XYZ RGB dragon and Lucy.
Both scans are decimated with libigl's manifold edge collapse to exactly 2,562 vertices and 5,120 faces, genus 0,
which are the icosphere's numbers. All meshes are rescaled to area 4π, so the shape is the only thing that changes.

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

PoissonNet has 199,556 parameters and DiffusionNet has 116,100.

What we take from it:

- PoissonNet is weakest on Mid on every shape, and the complex scans make every band worse, not better. Its Mid dip
  does not come from the icosphere being too easy.
- Its error sits near the band boundaries. For a mode whose eigenvalue is within 0.05 decades of a cut-off, only
  about 36% of its energy ends up in the right output; more than half a decade away, 87–93% does. That profile is
  the same on all three shapes. Mid and High-1 lie between two cut-offs that are less than a factor 4 apart, so most of
  their modes fall in that zone.
- Because the bands are defined by mode index at equal area, the cut-offs land at nearly the same eigenvalues on every
  shape (λ ≈ 30–35, 112–117 and 409–421). What a new shape changes is the eigenfunctions, not where the task asks for
  a cut.
- Against DiffusionNet with K = 64, PoissonNet wins both high bands on every shape, by 8 to 13 points on High-1 and 23
  to 26 on High-2. It loses Low and Mid, where the K = 64 basis gives DiffusionNet an exact low-pass. DiffusionNet with
  K = 128 still gets about 75–80% on the high bands for a simple reason: subtracting its exact low-pass part from the
  input gives High-1 + High-2 exactly, which alone is worth 50% on each. Its gradient features add the rest.
- The loss weighting is not the cause. Every band has the same energy in every example, so a Mid mode carries about 25
  times the loss weight of a High-2 mode.

Missed/leaked error splits, the per-mode table and the figure are in `results/band_benchmark/`.

## Screened PoissonNet

DiffusionNet has an explicit low-pass filter, `exp(−λt)` on each eigenvector. The Poisson solve has none: on a
gradient field `f = ∇s` it returns `s` itself, so it multiplies every frequency by 1. Adding a screening term changes
that:

```
(L + α M) u = Gᵀ M_F f     ⇒     on f = ∇s, each mode is multiplied by λ / (λ + α)
```

That is a high-pass with its knee at λ ≈ α. The block splits its channels into groups, and each group is solved with
its own α. The MLP after the solve sees the outputs of all the groups, so it can take differences between two high-passes
and build band-passes. Everything else is the official PoissonNet block. In `poisson_extension/bandbench.py` this is model
`screened`: `SparsePoissonNet` with four screened solvers. With a single group and the official solver, the same class is
the official model, which is how `official` is run.

On the icosphere, one seed, α = 1, 10, 100, 1000, it reached 96.9 / 92.8 / 92.1 / 96.3, without computing any
eigenvectors. A grid spaced by factors of 10 is enough: one decade between knees lets neighbouring filters overlap, so
their differences are usable band-passes. Learning α (exact gradient `∂ℓ/∂α = −aᵀ M u` from the adjoint solve that the
backward pass already does) did not improve the scores. From a bad start, such as α = 2, 4, 8, 16, the learned values
stayed below 50 and two of them merged near 12, well below the first band edge (λ ≈ 35). These runs are in
`notebooks/synthetic_benchmark_learned_alpha.ipynb`.

On the dragon, with the same four α and 3 seeds, the screened model gets 97.0 / 93.2 / 91.7 / 96.2.

### More bands

Does the same four-α grid still separate finer splits? We cut the dragon's spectrum into 5 and 6 bands (cuts at the
largest eigenvalue gap near modes 25, 76, 230, 700 and 25, 58, 132, 305, 700) and kept everything else fixed. Mean
band R² over 3 seeds:

| model | 4 bands | 5 bands | 6 bands |
|---|---|---|---|
| screened PoissonNet, α = 1, 10, 100, 1000 | 94.5 | 93.1 | 90.4 |
| DiffusionNet, K = 128 | – | 76.9 | 75.8 |
| DiffusionNet, K = 64 | – | 65.3 | 61.6 |

With 6 bands the screened model stays at 87.6 or above on every band. DiffusionNet does well up to roughly its basis
size and then drops: with 6 bands one cut falls at mode 127, and K = 128 gets 93.4 on the band below it and 46 two
bands higher. A least-squares estimate of what polynomials of the four filter responses can separate
(`scripts/capacity.py`) predicted 85.8 for 6 bands; the trained networks do better on every band. Per-band tables and
run files are in `results/more_bands/`, and the Colab cell that ran them is `notebooks/cells/more_bands.py`.

## Power spectrum on real geometry

The paper's Fig. 4 compares the power spectrum of the network features on a crumpled sheet. Here is a version with a
ground truth. The network sees a scan projected on its first 16 Laplace–Beltrami modes, and has to output the real
coordinates. The meshes have 10,002 vertices, and the spectra use the first 1,025 modes. Training runs 3,000
full-batch steps. Share of the true power in modes 512–1024 that comes out wrong (one seed, CPU):

| model | dragon | Lucy |
|---|---|---|
| screened PoissonNet | 1.3% | 0.9% |
| DiffusionNet, K = 128 | 12% | 10% |
| PoissonNet (official) | 52% | 94% |
| pointwise MLP | 128% | 102% |

The official model reproduces the shape well up to about mode 100, then under-produces high-frequency power. It is a
single-shape fitting task with one seed, and the official model's loss was still decreasing at 3,000 steps. The
notebook includes a 12,000-step run to check whether that gap closes. Figure and per-mode spectra are in
`results/power_seed0/`.

## Report and talk

`docs/` holds the written report (`report.pdf`), the slides and the spoken script of the 20-minute presentation, with
their LaTeX sources. `teaser.png`, `teaser_repose.png` and `fig4_power.png` are figures from the PoissonNet paper, used
in the talk.

## Running it

The code needs the official PoissonNet repository on the Python path (it reuses its blocks unchanged), plus
`torch`, `cholespy`, `libigl`, `trimesh`, `scipy` and `matplotlib`:

```
git clone https://github.com/ArmanMaesumi/poissonnet.git
pip install torch cholespy libigl trimesh scipy matplotlib
export PYTHONPATH=$PWD/poissonnet:$PWD
```

```python
import torch
from poisson_extension import bandbench as bb
D = bb.build("meshes/dragon_2562.obj", torch.device("cuda"))
result, model = bb.run(D, "official", seed=0)     # models: official, screened, dn64, dn128, mlp
```

`notebooks/band_benchmark_real_scans.ipynb` runs the whole grid on Colab. It saves each run to Drive, skips runs
already finished and redoes any run that ended with NaN scores. Each official PoissonNet run takes about 20 minutes
on an L4 and each DiffusionNet run about 4. `scripts/summarize_band_runs.py` rebuilds the tables and the figure from
the run files, and `scripts/prepare_meshes.py` decimates a scan.

The first official PoissonNet run on the dragon diverged to NaN at step 1,750, and a rerun with the same seed did
not. Since then, training goes through a guard that is the same for every model. It skips a step whose loss or
gradient is not finite, or whose loss is over 20 times the recent median. If the weights themselves become
non-finite, it reloads the last snapshot and halves the learning rate. In the 27 runs reported above it fired once,
skipping one step, with no rollback. Each run file records its guard interventions.

## Notes

- The sparse PoissonNet used here gives the same outputs as the unmodified official model with a dense gradient
  operator, to 2e-6.
- The seeds change the initialisation and the training signals; the test set is fixed. The standard deviations above
  therefore measure training variability only.
- Meshes: the dragon and Lucy come from the copies in
  [alecjacobson/common-3d-test-models](https://github.com/alecjacobson/common-3d-test-models). The originals are from
  the Stanford 3D Scanning Repository (Lucy) and XYZ RGB Inc. (dragon), and their usage terms apply.
- DiffusionNet is the version from the course's TD4 notebook (Sharp et al., 2022), used without dropout.
