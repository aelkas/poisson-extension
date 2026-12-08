# More bands on the dragon: band R² (%), mean ± std over seeds 0-2

Fixed screening α = 1, 10, 100, 1000. Same protocol as the 4-band benchmark (2,812 steps, batch 32, 1,000 test signals). No divergence-guard interventions in any run.


## 4 bands, cuts at modes 37/122/501 (λ 34/112/413); pointwise floor 25.0%

| model | B1 | B2 | B3 | B4 | mean |
|---|---|---|---|---|---|
| screened | 97.0 ± 0.0 | 93.2 ± 0.0 | 91.7 ± 0.0 | 96.2 ± 0.0 | 94.5 |
| capacity prediction (screened) | 95.6 | 92.8 | 91.1 | 94.8 | 93.6 |

## 5 bands, cuts at modes 29/81/228/702 (λ 26/73/205/533); pointwise floor 20.0%

| model | B1 | B2 | B3 | B4 | B5 | mean |
|---|---|---|---|---|---|---|
| screened | 96.3 ± 0.2 | 92.4 ± 0.2 | 91.2 ± 0.1 | 90.9 ± 0.1 | 94.8 ± 0.0 | 93.1 |
| dn128 | 96.8 ± 0.0 | 92.8 ± 0.0 | 83.1 ± 0.4 | 52.6 ± 0.3 | 59.1 ± 0.4 | 76.9 |
| dn64 | 96.8 ± 0.0 | 86.6 ± 0.3 | 58.9 ± 0.6 | 40.3 ± 0.2 | 44.0 ± 0.2 | 65.3 |
| capacity prediction (screened) | 96 | 91 | 88 | 88 | 93 | 91.2 |

## 6 bands, cuts at modes 29/53/127/302/702 (λ 26/52/117/270/533); pointwise floor 16.7%

| model | B1 | B2 | B3 | B4 | B5 | B6 | mean |
|---|---|---|---|---|---|---|---|
| screened | 95.0 ± 0.1 | 87.6 ± 0.3 | 88.0 ± 0.1 | 88.9 ± 0.1 | 88.3 ± 0.0 | 94.5 ± 0.0 | 90.4 |
| dn128 | 95.3 ± 0.2 | 91.4 ± 0.5 | 93.4 ± 0.3 | 76.6 ± 0.7 | 45.6 ± 0.3 | 52.7 ± 0.5 | 75.8 |
| dn64 | 95.4 ± 0.5 | 94.0 ± 0.1 | 70.9 ± 1.3 | 38.8 ± 1.1 | 34.0 ± 0.6 | 36.7 ± 0.8 | 61.6 |
| capacity prediction (screened) | 94 | 84 | 83 | 82 | 80 | 92 | 85.8 |
