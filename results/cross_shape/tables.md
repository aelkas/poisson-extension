# Cross-shape generalisation, 6 bands: band R² (%), mean ± std over seeds

## Train on icosphere + Lucy + armadillo, test on the dragon

Train: icosphere + Lucy + armadillo (one shared model, each step one shape with its own operators). Test: dragon never seen. Bands cut at the same eigenvalues on every shape (dragon cuts, λ ≈ 26/52/117/270/533); dragon bands and 1,000-signal test set identical to the dragon-trained runs in `results/more_bands/`. Full protocol (2,812 steps × batch 32, width 64), Colab GPU. Screened seed 1 is missing (n = 2). The screened model in this table is `screened_gelu`, the official GELU length nonlinearity. No divergence-guard interventions.

| model: trained on → tested on | n | B1 | B2 | B3 | B4 | B5 | B6 | mean |
|---|---|---|---|---|---|---|---|---|
| screened: dragon → dragon | 3 | 95.0 ± 0.1 | 87.6 ± 0.3 | 88.0 ± 0.1 | 88.9 ± 0.1 | 88.3 ± 0.0 | 94.5 ± 0.0 | 90.4 |
| screened: ico+Lucy+arm → **dragon (held out)** | 2 | 94.4 ± 0.0 | 86.0 ± 0.1 | 87.6 ± 0.0 | 88.4 ± 0.1 | 88.2 ± 0.1 | 94.5 ± 0.1 | 89.8 |
| screened: ico+Lucy+arm → icosphere (in distr.) | 2 | 95.1 ± 0.1 | 89.0 ± 0.3 | 89.3 ± 0.0 | 88.2 ± 0.0 | 90.1 ± 0.1 | 95.1 ± 0.0 | 91.1 |
| screened: ico+Lucy+arm → Lucy (in distr.) | 2 | 93.8 ± 0.0 | 86.2 ± 0.1 | 88.3 ± 0.0 | 88.1 ± 0.0 | 87.9 ± 0.2 | 94.5 ± 0.1 | 89.8 |
| screened: ico+Lucy+arm → armadillo (in distr.) | 2 | 94.5 ± 0.1 | 87.8 ± 0.1 | 88.0 ± 0.0 | 87.5 ± 0.1 | 88.2 ± 0.2 | 94.3 ± 0.1 | 90.1 |
| dn128: dragon → dragon | 3 | 95.3 ± 0.2 | 91.4 ± 0.7 | 93.4 ± 0.3 | 76.6 ± 0.8 | 45.6 ± 0.4 | 52.7 ± 0.6 | 75.8 |
| dn128: ico+Lucy+arm → **dragon (held out)** | 3 | 94.7 ± 0.3 | 89.4 ± 1.2 | 92.3 ± 0.3 | 73.5 ± 2.3 | 44.1 ± 1.2 | 50.7 ± 1.5 | 74.1 |
| dn128: ico+Lucy+arm → icosphere (in distr.) | 3 | 95.0 ± 0.2 | 91.6 ± 0.9 | 91.7 ± 0.2 | 79.0 ± 1.9 | 47.7 ± 1.6 | 53.6 ± 1.7 | 76.4 |
| dn128: ico+Lucy+arm → Lucy (in distr.) | 3 | 94.0 ± 0.2 | 89.6 ± 1.0 | 91.5 ± 0.2 | 74.9 ± 2.2 | 45.5 ± 1.4 | 51.7 ± 1.6 | 74.5 |
| dn128: ico+Lucy+arm → armadillo (in distr.) | 3 | 94.8 ± 0.3 | 90.9 ± 1.0 | 91.3 ± 0.2 | 73.8 ± 2.2 | 45.6 ± 1.4 | 51.6 ± 1.6 | 74.7 |
| dn64: dragon → dragon | 3 | 95.4 ± 0.7 | 94.0 ± 0.1 | 70.9 ± 1.6 | 38.8 ± 1.3 | 34.0 ± 0.7 | 36.7 ± 1.0 | 61.6 |
| dn64: ico+Lucy+arm → **dragon (held out)** | 3 | 95.5 ± 0.3 | 93.1 ± 0.1 | 67.4 ± 0.2 | 38.9 ± 0.9 | 33.9 ± 0.4 | 36.4 ± 0.6 | 60.9 |
| dn64: ico+Lucy+arm → icosphere (in distr.) | 3 | 96.2 ± 0.9 | 94.0 ± 0.1 | 82.1 ± 0.1 | 47.7 ± 1.3 | 37.3 ± 0.4 | 39.5 ± 0.7 | 66.1 |
| dn64: ico+Lucy+arm → Lucy (in distr.) | 3 | 94.8 ± 0.4 | 92.8 ± 0.2 | 77.5 ± 0.3 | 43.0 ± 1.1 | 35.9 ± 0.4 | 38.3 ± 0.7 | 63.7 |
| dn64: ico+Lucy+arm → armadillo (in distr.) | 3 | 95.7 ± 0.4 | 93.5 ± 0.2 | 77.5 ± 0.2 | 42.5 ± 1.2 | 36.1 ± 0.4 | 38.3 ± 0.7 | 63.9 |
Held-out dragon minus dragon-trained (mean over bands): screened −0.6, DN128 −1.7, DN64 −0.7.

## Train on the icosphere only, test on all four shapes

Same cuts, protocol and test sets. The screened model here uses the sigmoid length nonlinearity (`screened` in `bandbench.py`); with the official GELU one, the same run scored −6,599 on Lucy, −353 on armadillo and −129 on the dragon. Screened seeds 0, 1, 2 and 5 (n = 4); DiffusionNet seeds 0–5 (n = 6). Run files in `icosphere_only_runs/`.

| model | tested on | n | B1 | B2 | B3 | B4 | B5 | B6 | mean |
|---|---|---|---|---|---|---|---|---|---|
| screened | icosphere (in distr.) | 4 | 94.4 ± 0.3 | 87.9 ± 0.9 | 87.8 ± 0.4 | 85.5 ± 0.7 | 85.9 ± 1.8 | 93.6 ± 0.6 | 89.2 |
| screened | **dragon (held out)** | 4 | 93.2 ± 0.3 | 83.0 ± 0.9 | 83.0 ± 0.2 | 82.8 ± 0.4 | 81.6 ± 0.6 | 89.8 ± 1.5 | 85.6 |
| screened | **Lucy (held out)** | 4 | 92.0 ± 0.4 | 82.4 ± 1.4 | 83.9 ± 0.3 | 83.1 ± 0.4 | 80.7 ± 0.5 | 88.8 ± 2.3 | 85.1 |
| screened | **armadillo (held out)** | 4 | 93.2 ± 0.3 | 84.3 ± 1.3 | 82.8 ± 0.9 | 81.0 ± 0.9 | 80.9 ± 0.6 | 89.2 ± 1.8 | 85.2 |
| dn128 | icosphere (in distr.) | 6 | 97.0 ± 0.6 | 94.0 ± 0.3 | 92.2 ± 0.3 | 79.6 ± 2.0 | 47.3 ± 1.5 | 53.1 ± 1.7 | 77.2 |
| dn128 | **dragon (held out)** | 6 | 93.9 ± 1.4 | 84.2 ± 4.8 | 90.7 ± 1.3 | 70.3 ± 1.5 | 42.5 ± 1.0 | 49.1 ± 1.3 | 71.8 |
| dn128 | **Lucy (held out)** | 6 | 93.5 ± 1.2 | 85.5 ± 3.8 | 90.3 ± 1.2 | 73.0 ± 1.4 | 44.3 ± 1.1 | 50.4 ± 1.3 | 72.8 |
| dn128 | **armadillo (held out)** | 6 | 94.5 ± 1.2 | 86.8 ± 3.8 | 90.2 ± 1.2 | 71.9 ± 1.4 | 44.3 ± 1.2 | 50.3 ± 1.3 | 73.0 |
| dn64 | icosphere (in distr.) | 6 | 97.6 ± 0.4 | 94.9 ± 0.2 | 83.5 ± 0.8 | 50.3 ± 1.9 | 37.8 ± 0.5 | 40.3 ± 0.8 | 67.4 |
| dn64 | **dragon (held out)** | 6 | 91.8 ± 1.9 | 90.0 ± 1.1 | 62.7 ± 1.5 | 38.1 ± 0.9 | 33.3 ± 0.4 | 36.2 ± 0.7 | 58.7 |
| dn64 | **Lucy (held out)** | 6 | 91.9 ± 1.6 | 90.3 ± 0.9 | 75.1 ± 1.4 | 43.1 ± 1.3 | 35.9 ± 0.5 | 38.4 ± 0.8 | 62.5 |
| dn64 | **armadillo (held out)** | 6 | 93.3 ± 1.4 | 91.2 ± 0.8 | 75.0 ± 1.4 | 42.8 ± 1.3 | 36.0 ± 0.5 | 38.5 ± 0.8 | 62.8 |
