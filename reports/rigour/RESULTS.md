# Rigour fixes: dev/test boundary and reporting delays

## 1. Dev/test boundary: Step 6 choices re-made

| disease | stage | candidate | dev rel. MAE, old rule | new rule | choice |
|---|---|---|---|---|---|
| covid | A | Step 5 neural ODE | 1.307 | 1.348 |  |
| covid | A | + variant share | 1.491 | 1.552 |  |
| covid | A | + per-country vector | 1.260 | 1.299 | **chosen** |
| covid | B | stage A choice | 1.224 | 1.262 |  |
| covid | B | hidden 64 | 1.279 | 1.327 |  |
| covid | B | shorter window | 1.364 | 1.416 |  |
| covid | B | longer window | 1.222 | 1.259 | **chosen** |
| covid |  | dev cells | 2088 | 1998 |  |
| flu | A | Step 5 neural ODE | 0.956 | 0.960 |  |
| flu | A | + humidity | 0.923 | 0.930 | **chosen** |
| flu | A | + per-country vector | 0.966 | 0.973 |  |
| flu | B | stage A choice | 0.893 | 0.901 |  |
| flu | B | hidden 64 | 1.055 | 1.064 |  |
| flu | B | shorter window | 0.870 | 0.869 | **chosen** |
| flu | B | longer window | 0.895 | 0.902 |  |
| flu |  | dev cells | 1902 | 1868 |  |
| dengue | A | Step 5 neural ODE | 1.064 | 1.057 |  |
| dengue | A | + per-country vector | 1.057 | 1.051 | **chosen** |
| dengue | B | stage A choice | 1.051 | 1.044 |  |
| dengue | B | hidden 64 | 1.121 | 1.116 |  |
| dengue | B | shorter window | 1.066 | 1.059 |  |
| dengue | B | longer window | 1.023 | 1.016 | **chosen** |
| dengue |  | dev cells | 256 | 253 |  |

Every Step 6 choice unchanged: **True**.

## 1. Dev/test boundary: Step 7 choices re-made

| run | candidate | single COVID | LODO COVID | single flu | LODO flu | single dengue | LODO dengue | mean |
|---|---|---|---|---|---|---|---|---|
| old | weather, 52 weeks | 1.675 | 1.842 | 0.764 | 5.652 | 1.199 | 1.302 | 2.072 |
| old | case history only, 52 weeks | 1.085 | 1.021 | 0.788 | 1.573 | 1.018 | 1.428 | 1.152 |
| old | weather, 26 weeks | 1.809 | 1.949 | 0.782 | 5.888 | 1.202 | 1.156 | 2.131 |
| old | dev cells | 2088 |  | 394 |  | 256 |  |  |
| new | weather, 52 weeks | 1.736 | 1.435 | 0.694 | 5.885 | 1.199 | 1.228 | 2.029 |
| new | case history only, 52 weeks | 1.106 | 1.595 | 0.763 | 1.537 | 1.017 | 1.341 | 1.226 |
| new | weather, 26 weeks | 1.881 | 1.541 | 0.720 | 5.802 | 1.202 | 1.127 | 2.045 |
| new | dev cells | 1998 |  | 360 |  | 253 |  |  |

| run | pretrained as is | 30 steps | 100 steps | 300 steps | from scratch | dev cells |
|---|---|---|---|---|---|---|
| old | 1.074 | 1.150 | 1.166 | 1.208 | 1.386 | 2088 |
| new | 1.101 | 1.283 | 1.290 | 1.309 | 1.429 | 1998 |

Every Step 7 choice unchanged: **True**.

## 1. Dev/test boundary: headline test comparisons

| comparison | test cells | covid | flu | dengue |
|---|---|---|---|---|
| tuned NODE / Chronos | test | 0.957 [0.83, 1.14] | 1.090 [1.02, 1.16] | 1.045 [0.94, 1.16] |
| tuned NODE / Chronos | test without shared target weeks | 0.955 [0.83, 1.14] | 1.090 [1.02, 1.16] | 1.045 [0.94, 1.16] |
| tuned NODE / TimesFM | test | 1.016 [0.94, 1.16] | 0.978 [0.90, 1.09] | 0.916 [0.84, 1.03] |
| tuned NODE / TimesFM | test without shared target weeks | 1.016 [0.93, 1.16] | 0.978 [0.90, 1.09] | 0.916 [0.84, 1.03] |
| tuned NODE / LightGBM | test | 0.870 [0.75, 1.03] | 1.000 [0.94, 1.06] | 0.924 [0.83, 1.05] |
| tuned NODE / LightGBM | test without shared target weeks | 0.870 [0.75, 1.03] | 1.000 [0.94, 1.06] | 0.924 [0.83, 1.05] |
| NODE + FMs / FMs (ens_node_fm / ens_fm) | test | 0.971 [0.94, 1.00] | 0.974 [0.95, 1.01] | 0.963 [0.93, 1.00] |
| NODE + FMs / FMs (ens_node_fm / ens_fm) | test without shared target weeks | 0.970 [0.94, 1.00] | 0.974 [0.95, 1.01] | 0.963 [0.93, 1.00] |
| never saw it / trained on it (xd_lodo / xd_single) | test | 1.162 [1.04, 1.69] | 2.194 [1.89, 2.54] | 1.276 [1.17, 1.40] |
| never saw it / trained on it (xd_lodo / xd_single) | test without shared target weeks | 1.163 [1.04, 1.69] | 2.194 [1.89, 2.54] | 1.276 [1.17, 1.40] |
| physics / no physics, never saw it | test | 1.086 [1.02, 1.24] | 1.777 [1.59, 1.96] | 1.158 [1.03, 1.34] |
| physics / no physics, never saw it | test without shared target weeks | 1.087 [1.02, 1.24] | 1.777 [1.59, 1.96] | 1.158 [1.03, 1.34] |
| physics / no physics, trained on it | test | 1.044 [0.99, 1.06] | 0.996 [0.98, 1.02] | 1.013 [0.99, 1.05] |
| physics / no physics, trained on it | test without shared target weeks | 1.044 [0.99, 1.06] | 0.996 [0.98, 1.02] | 1.013 [0.99, 1.05] |
| physics off / on (Step 8, 5 seeds) | test | 1.017 [0.98, 1.05] | 1.013 [0.99, 1.04] | 1.002 [0.98, 1.03] |
| physics off / on (Step 8, 5 seeds) | test without shared target weeks | 1.016 [0.98, 1.05] | 1.013 [0.99, 1.04] | 1.002 [0.98, 1.03] |

## 2. Reporting delays: headline comparisons by lag (test period)

Relative MAE vs the naive forecast *with the same lag*:

| disease | model | lag 0 |
|---|---|---|
| covid | lightgbm | 0.877 |
| covid | chronos | 0.797 |
| covid | timesfm | 0.751 |
| covid | neural_ode | 0.826 |
| covid | neural_ode_tuned | 0.763 |
| covid | ens_fm | 0.767 |
| covid | ens_node_fm | 0.745 |
| covid | cells | 4546 |
| flu | lightgbm | 0.783 |
| flu | chronos | 0.719 |
| flu | timesfm | 0.802 |
| flu | neural_ode | 0.818 |
| flu | neural_ode_tuned | 0.784 |
| flu | ens_fm | 0.729 |
| flu | ens_node_fm | 0.710 |
| flu | cells | 5419 |
| dengue | lightgbm | 0.778 |
| dengue | chronos | 0.688 |
| dengue | timesfm | 0.785 |
| dengue | neural_ode | 0.729 |
| dengue | neural_ode_tuned | 0.719 |
| dengue | ens_fm | 0.724 |
| dengue | ens_node_fm | 0.697 |
| dengue | cells | 1404 |

Ratios (95% block-bootstrap intervals):

| comparison | lag | covid | flu | dengue |
|---|---|---|---|---|
| tuned NODE / Chronos | 0 | 0.957 [0.83, 1.14] | 1.090 [1.02, 1.16] | 1.045 [0.94, 1.16] |
| tuned NODE / TimesFM | 0 | 1.016 [0.94, 1.16] | 0.978 [0.90, 1.09] | 0.916 [0.84, 1.03] |
| tuned NODE / LightGBM | 0 | 0.870 [0.75, 1.03] | 1.000 [0.94, 1.06] | 0.924 [0.83, 1.05] |
| NODE + FMs / FMs (ens_node_fm / ens_fm) | 0 | 0.971 [0.94, 1.00] | 0.974 [0.95, 1.01] | 0.963 [0.93, 1.00] |
| never saw it / trained on it (xd_lodo / xd_single) | 0 | 1.162 [1.04, 1.69] | 2.194 [1.89, 2.54] | 1.276 [1.17, 1.40] |
| physics / no physics, never saw it | 0 | 1.086 [1.02, 1.24] | 1.777 [1.59, 1.96] | 1.158 [1.03, 1.34] |
| physics / no physics, trained on it | 0 | 1.044 [0.99, 1.06] | 0.996 [0.98, 1.02] | 1.013 [0.99, 1.05] |
| physics off / on (Step 8, 5 seeds) | 0 | 1.017 [0.98, 1.05] | 1.013 [0.99, 1.04] | 1.002 [0.98, 1.03] |

