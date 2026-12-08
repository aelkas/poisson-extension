## R² (%) per band, mean ± sample std over seeds

| shape | model | n | Low | Mid | High-1 | High-2 |
|---|---|---|---|---|---|---|
| icosphere | Official PoissonNet | 3 | 79.1 ± 0.1 | 56.0 ± 0.3 | 69.1 ± 0.2 | 86.4 ± 0.2 |
| icosphere | DiffusionNet K=64 | 3 | 97.5 ± 0.1 | 90.2 ± 0.0 | 56.4 ± 0.4 | 60.4 ± 0.5 |
| icosphere | DiffusionNet K=128 | 3 | 97.0 ± 0.0 | 94.5 ± 0.0 | 79.6 ± 0.6 | 81.6 ± 0.7 |
| dragon | Official PoissonNet | 3 | 72.9 ± 0.1 | 46.6 ± 0.0 | 60.7 ± 0.1 | 80.5 ± 0.2 |
| dragon | DiffusionNet K=64 | 3 | 97.5 ± 0.2 | 82.6 ± 0.4 | 50.3 ± 0.0 | 56.4 ± 0.0 |
| dragon | DiffusionNet K=128 | 3 | 97.0 ± 0.1 | 95.7 ± 0.0 | 75.3 ± 0.6 | 76.5 ± 0.6 |
| lucy | Official PoissonNet | 3 | 75.9 ± 0.1 | 50.1 ± 0.1 | 60.8 ± 0.1 | 81.7 ± 0.1 |
| lucy | DiffusionNet K=64 | 3 | 97.9 ± 0.0 | 87.0 ± 0.1 | 53.3 ± 0.3 | 58.4 ± 0.3 |
| lucy | DiffusionNet K=128 | 3 | 97.6 ± 0.2 | 96.5 ± 0.2 | 75.9 ± 1.1 | 76.9 ± 1.1 |


## Missed (% of band energy: the band's own modes in the wrong amount)

| shape | model | n | Low | Mid | High-1 | High-2 |
|---|---|---|---|---|---|---|
| icosphere | Official PoissonNet | 3 | 9.5 ± 0.2 | 20.9 ± 0.3 | 13.3 ± 0.3 | 8.1 ± 0.1 |
| icosphere | DiffusionNet K=64 | 3 | 1.2 ± 0.1 | 5.5 ± 0.2 | 25.3 ± 0.3 | 17.1 ± 0.3 |
| icosphere | DiffusionNet K=128 | 3 | 1.4 ± 0.0 | 2.3 ± 0.1 | 13.9 ± 0.7 | 5.7 ± 0.1 |
| dragon | Official PoissonNet | 3 | 11.4 ± 0.3 | 29.9 ± 0.4 | 18.4 ± 0.3 | 11.8 ± 0.1 |
| dragon | DiffusionNet K=64 | 3 | 1.2 ± 0.1 | 10.1 ± 0.2 | 28.9 ± 0.3 | 20.9 ± 0.1 |
| dragon | DiffusionNet K=128 | 3 | 1.3 ± 0.0 | 1.8 ± 0.1 | 15.3 ± 0.3 | 8.7 ± 0.2 |
| lucy | Official PoissonNet | 3 | 10.3 ± 0.1 | 27.3 ± 0.3 | 18.2 ± 0.5 | 10.6 ± 0.1 |
| lucy | DiffusionNet K=64 | 3 | 0.9 ± 0.0 | 7.6 ± 0.1 | 27.0 ± 0.1 | 18.7 ± 0.3 |
| lucy | DiffusionNet K=128 | 3 | 1.0 ± 0.1 | 1.4 ± 0.1 | 14.7 ± 0.8 | 8.6 ± 0.3 |


## Leaked (% of band energy: other bands' modes let through)

| shape | model | n | Low | Mid | High-1 | High-2 |
|---|---|---|---|---|---|---|
| icosphere | Official PoissonNet | 3 | 11.3 ± 0.1 | 23.0 ± 0.2 | 17.6 ± 0.3 | 5.5 ± 0.1 |
| icosphere | DiffusionNet K=64 | 3 | 1.3 ± 0.0 | 4.4 ± 0.1 | 18.4 ± 0.1 | 22.5 ± 0.2 |
| icosphere | DiffusionNet K=128 | 3 | 1.6 ± 0.0 | 3.1 ± 0.1 | 6.5 ± 0.1 | 12.7 ± 0.6 |
| dragon | Official PoissonNet | 3 | 15.6 ± 0.4 | 23.5 ± 0.5 | 20.9 ± 0.2 | 7.7 ± 0.1 |
| dragon | DiffusionNet K=64 | 3 | 1.3 ± 0.1 | 7.3 ± 0.2 | 20.8 ± 0.3 | 22.7 ± 0.1 |
| dragon | DiffusionNet K=128 | 3 | 1.7 ± 0.1 | 2.5 ± 0.0 | 9.4 ± 0.3 | 14.8 ± 0.4 |
| lucy | Official PoissonNet | 3 | 13.8 ± 0.0 | 22.6 ± 0.3 | 21.1 ± 0.5 | 7.7 ± 0.2 |
| lucy | DiffusionNet K=64 | 3 | 1.3 ± 0.0 | 5.4 ± 0.0 | 19.7 ± 0.4 | 22.9 ± 0.2 |
| lucy | DiffusionNet K=128 | 3 | 1.3 ± 0.1 | 2.1 ± 0.1 | 9.3 ± 0.3 | 14.5 ± 0.8 |


## Per-mode routing score (%) by distance to the nearest cut-off (decades of eigenvalue)

| shape | model | n | 0–0.05 | 0.05–0.1 | 0.1–0.2 | 0.2–0.3 | 0.3–0.5 | 0.5–10 |
|---|---|---|---|---|---|---|---|---|
| dragon | DiffusionNet K=128 | 3 | 43.8 | 64.1 | 79.4 | 85.8 | 87.6 | 88.9 |
| dragon | DiffusionNet K=64 | 3 | 43.9 | 50.4 | 58.4 | 61.7 | 63.4 | 65.7 |
| dragon | Official PoissonNet | 3 | 35.8 | 43.9 | 56.8 | 70.0 | 83.6 | 87.2 |
| icosphere | DiffusionNet K=128 | 3 | 43.6 | 71.9 | 85.7 | 91.6 | 93.2 | 94.6 |
| icosphere | DiffusionNet K=64 | 3 | 45.2 | 58.0 | 65.1 | 68.5 | 69.0 | 74.7 |
| icosphere | Official PoissonNet | 3 | 36.0 | 47.7 | 63.8 | 81.6 | 92.4 | 93.0 |
| lucy | DiffusionNet K=128 | 3 | 44.1 | 64.5 | 79.3 | 86.1 | 87.8 | 89.2 |
| lucy | DiffusionNet K=64 | 3 | 43.2 | 52.6 | 61.7 | 65.7 | 66.4 | 68.0 |
| lucy | Official PoissonNet | 3 | 35.6 | 43.6 | 55.9 | 70.1 | 85.7 | 90.4 |


## Divergence guard interventions
dragon official seed 1: 1 skipped steps, 0 rollbacks


## Parameters
dn128: 116,100, dn64: 116,100, official: 199,556