# Rigour fixes: dev/test boundary and reporting delays

## 1. Dev/test boundary: tuning choices re-made

| disease | stage | candidate | dev rel. MAE, old rule | new rule | choice |
|---|---|---|---|---|---|
| covid | A | base neural ODE | 1.307 | 1.348 |  |
| covid | A | + variant share | 1.491 | 1.552 |  |
| covid | A | + per-country vector | 1.260 | 1.299 | **chosen** |
| covid | B | stage A choice | 1.224 | 1.262 |  |
| covid | B | hidden 64 | 1.279 | 1.327 |  |
| covid | B | shorter window | 1.364 | 1.416 |  |
| covid | B | longer window | 1.222 | 1.259 | **chosen** |
| covid |  | dev cells | 2088 | 1998 |  |
| flu | A | base neural ODE | 0.956 | 0.960 |  |
| flu | A | + humidity | 0.923 | 0.930 | **chosen** |
| flu | A | + per-country vector | 0.966 | 0.973 |  |
| flu | B | stage A choice | 0.893 | 0.901 |  |
| flu | B | hidden 64 | 1.055 | 1.064 |  |
| flu | B | shorter window | 0.870 | 0.869 | **chosen** |
| flu | B | longer window | 0.895 | 0.902 |  |
| flu |  | dev cells | 1902 | 1868 |  |
| dengue | A | base neural ODE | 1.064 | 1.057 |  |
| dengue | A | + per-country vector | 1.057 | 1.051 | **chosen** |
| dengue | B | stage A choice | 1.051 | 1.044 |  |
| dengue | B | hidden 64 | 1.121 | 1.116 |  |
| dengue | B | shorter window | 1.066 | 1.059 |  |
| dengue | B | longer window | 1.023 | 1.016 | **chosen** |
| dengue |  | dev cells | 256 | 253 |  |

Every tuning choice unchanged: **True**.

## 1. Dev/test boundary: cross-disease choices re-made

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

Every cross-disease choice unchanged: **True**.

## 1. Dev/test boundary: headline test comparisons

| comparison | test cells | covid | flu | dengue |
|---|---|---|---|---|
| tuned NODE / Chronos | test | 0.957 [0.85, 1.13] | 1.090 [1.02, 1.16] | 1.045 [0.95, 1.18] |
| tuned NODE / Chronos | test without shared target weeks | 0.955 [0.85, 1.13] | 1.090 [1.02, 1.16] | 1.045 [0.95, 1.18] |
| tuned NODE / TimesFM | test | 1.016 [0.94, 1.16] | 0.978 [0.90, 1.08] | 0.916 [0.84, 1.03] |
| tuned NODE / TimesFM | test without shared target weeks | 1.016 [0.94, 1.15] | 0.978 [0.90, 1.08] | 0.916 [0.84, 1.03] |
| tuned NODE / LightGBM | test | 0.870 [0.76, 1.03] | 1.000 [0.94, 1.05] | 0.924 [0.84, 1.05] |
| tuned NODE / LightGBM | test without shared target weeks | 0.870 [0.76, 1.03] | 1.000 [0.94, 1.05] | 0.924 [0.84, 1.05] |
| NODE + FMs / FMs (ens_node_fm / ens_fm) | test | 0.971 [0.95, 1.00] | 0.974 [0.95, 1.01] | 0.963 [0.94, 1.00] |
| NODE + FMs / FMs (ens_node_fm / ens_fm) | test without shared target weeks | 0.970 [0.95, 1.00] | 0.974 [0.95, 1.01] | 0.963 [0.94, 1.00] |
| never saw it / trained on it (xd_lodo / xd_single) | test | 1.162 [1.03, 1.69] | 2.194 [1.88, 2.51] | 1.276 [1.17, 1.40] |
| never saw it / trained on it (xd_lodo / xd_single) | test without shared target weeks | 1.163 [1.03, 1.69] | 2.194 [1.88, 2.51] | 1.276 [1.17, 1.40] |
| physics / no physics, never saw it | test | 1.086 [1.03, 1.23] | 1.777 [1.59, 1.97] | 1.158 [1.04, 1.31] |
| physics / no physics, never saw it | test without shared target weeks | 1.087 [1.03, 1.24] | 1.777 [1.59, 1.97] | 1.158 [1.04, 1.31] |
| physics / no physics, trained on it | test | 1.044 [0.99, 1.06] | 0.996 [0.98, 1.02] | 1.013 [0.99, 1.05] |
| physics / no physics, trained on it | test without shared target weeks | 1.044 [0.99, 1.06] | 0.996 [0.98, 1.02] | 1.013 [0.99, 1.05] |
| physics off / on (ablations; 5 seeds, 3 at lag 2) | test | 1.017 [0.98, 1.05] | 1.013 [0.99, 1.04] | 1.002 [0.98, 1.03] |
| physics off / on (ablations; 5 seeds, 3 at lag 2) | test without shared target weeks | 1.016 [0.98, 1.05] | 1.013 [0.99, 1.04] | 1.002 [0.98, 1.03] |

## 2. Reporting delays: headline comparisons by lag (test period)

Relative MAE vs the naive forecast *with the same lag*:

| disease | model | lag 0 | lag 1 | lag 2 |
|---|---|---|---|---|
| covid | lightgbm | 0.877 | 0.866 | 0.902 |
| covid | chronos | 0.797 | 0.805 | 0.792 |
| covid | timesfm | 0.751 | 0.764 | 0.766 |
| covid | neural_ode | 0.826 | 0.875 | 1.014 |
| covid | neural_ode_tuned | 0.763 | 0.761 | 0.802 |
| covid | ens_fm | 0.767 | 0.779 | 0.774 |
| covid | ens_node_fm | 0.745 | 0.750 | 0.753 |
| covid | cells | 4546 | 4546 | 4546 |
| flu | lightgbm | 0.783 | 0.743 | 0.734 |
| flu | chronos | 0.719 | 0.701 | 0.688 |
| flu | timesfm | 0.802 | 0.768 | 0.764 |
| flu | neural_ode | 0.818 | 0.761 | 0.753 |
| flu | neural_ode_tuned | 0.784 | 0.758 | 0.736 |
| flu | ens_fm | 0.729 | 0.702 | 0.695 |
| flu | ens_node_fm | 0.710 | 0.676 | 0.681 |
| flu | cells | 5419 | 5412 | 5412 |
| dengue | lightgbm | 0.778 | 0.825 | 0.801 |
| dengue | chronos | 0.688 | 0.709 | 0.700 |
| dengue | timesfm | 0.785 | 0.805 | 0.828 |
| dengue | neural_ode | 0.729 | 0.700 | 0.765 |
| dengue | neural_ode_tuned | 0.719 | 0.709 | 0.806 |
| dengue | ens_fm | 0.724 | 0.730 | 0.744 |
| dengue | ens_node_fm | 0.697 | 0.700 | 0.739 |
| dengue | cells | 1404 | 1404 | 1404 |

Ratios (95% block-bootstrap intervals):

| comparison | lag | covid | flu | dengue |
|---|---|---|---|---|
| tuned NODE / Chronos | 0 | 0.957 [0.85, 1.13] | 1.090 [1.02, 1.16] | 1.045 [0.95, 1.18] |
| tuned NODE / Chronos | 1 | 0.946 [0.82, 1.09] | 1.080 [1.03, 1.12] | 1.001 [0.93, 1.08] |
| tuned NODE / Chronos | 2 | 1.012 [0.82, 1.29] | 1.069 [1.01, 1.13] | 1.152 [1.01, 1.31] |
| tuned NODE / TimesFM | 0 | 1.016 [0.94, 1.16] | 0.978 [0.90, 1.08] | 0.916 [0.84, 1.03] |
| tuned NODE / TimesFM | 1 | 0.997 [0.90, 1.12] | 0.987 [0.93, 1.05] | 0.881 [0.81, 1.01] |
| tuned NODE / TimesFM | 2 | 1.046 [0.87, 1.34] | 0.963 [0.89, 1.05] | 0.974 [0.91, 1.05] |
| tuned NODE / LightGBM | 0 | 0.870 [0.76, 1.03] | 1.000 [0.94, 1.05] | 0.924 [0.84, 1.05] |
| tuned NODE / LightGBM | 1 | 0.879 [0.74, 1.01] | 1.020 [0.97, 1.07] | 0.860 [0.74, 0.99] |
| tuned NODE / LightGBM | 2 | 0.889 [0.69, 1.16] | 1.002 [0.95, 1.06] | 1.007 [0.86, 1.15] |
| NODE + FMs / FMs (ens_node_fm / ens_fm) | 0 | 0.971 [0.95, 1.00] | 0.974 [0.95, 1.01] | 0.963 [0.94, 1.00] |
| NODE + FMs / FMs (ens_node_fm / ens_fm) | 1 | 0.963 [0.93, 0.99] | 0.964 [0.94, 0.98] | 0.958 [0.93, 0.99] |
| NODE + FMs / FMs (ens_node_fm / ens_fm) | 2 | 0.972 [0.93, 1.04] | 0.979 [0.96, 1.00] | 0.993 [0.95, 1.03] |
| never saw it / trained on it (xd_lodo / xd_single) | 0 | 1.162 [1.03, 1.69] | 2.194 [1.88, 2.51] | 1.276 [1.17, 1.40] |
| never saw it / trained on it (xd_lodo / xd_single) | 1 | - [-, -] | - [-, -] | - [-, -] |
| never saw it / trained on it (xd_lodo / xd_single) | 2 | - [-, -] | - [-, -] | - [-, -] |
| physics / no physics, never saw it | 0 | 1.086 [1.03, 1.23] | 1.777 [1.59, 1.97] | 1.158 [1.04, 1.31] |
| physics / no physics, never saw it | 1 | 1.104 [1.04, 1.23] | 2.009 [1.60, 2.24] | 1.212 [1.06, 1.43] |
| physics / no physics, never saw it | 2 | 1.243 [1.12, 1.36] | 1.586 [1.42, 1.81] | 1.077 [0.93, 1.34] |
| physics / no physics, trained on it | 0 | 1.044 [0.99, 1.06] | 0.996 [0.98, 1.02] | 1.013 [0.99, 1.05] |
| physics / no physics, trained on it | 1 | - [-, -] | - [-, -] | - [-, -] |
| physics / no physics, trained on it | 2 | - [-, -] | - [-, -] | - [-, -] |
| physics off / on (ablations; 5 seeds, 3 at lag 2) | 0 | 1.017 [0.98, 1.05] | 1.013 [0.99, 1.04] | 1.002 [0.98, 1.03] |
| physics off / on (ablations; 5 seeds, 3 at lag 2) | 1 | 1.024 [0.96, 1.07] | 0.988 [0.96, 1.01] | 1.015 [0.99, 1.05] |
| physics off / on (ablations; 5 seeds, 3 at lag 2) | 2 | 1.051 [0.93, 1.15] | 0.977 [0.95, 1.00] | 0.960 [0.91, 1.03] |

MAE relative to the lag-0 naive forecast (common cells of all lags):

| disease | model | lag 0 | lag 1 | lag 2 |
|---|---|---|---|---|
| covid | naive | 1.000 | 1.294 | 1.523 |
| covid | lightgbm | 0.877 | 1.120 | 1.374 |
| covid | chronos | 0.797 | 1.041 | 1.207 |
| covid | timesfm | 0.751 | 0.988 | 1.167 |
| covid | neural_ode | 0.826 | 1.132 | 1.544 |
| covid | neural_ode_tuned | 0.763 | 0.985 | 1.221 |
| covid | ens_fm | 0.767 | 1.008 | 1.179 |
| covid | ens_node_fm | 0.745 | 0.970 | 1.146 |
| covid | cells | 4546 | 4546 | 4546 |
| flu | naive | 1.000 | 1.280 | 1.517 |
| flu | lightgbm | 0.783 | 0.952 | 1.113 |
| flu | chronos | 0.719 | 0.898 | 1.043 |
| flu | timesfm | 0.802 | 0.983 | 1.159 |
| flu | neural_ode | 0.818 | 0.974 | 1.142 |
| flu | neural_ode_tuned | 0.784 | 0.970 | 1.116 |
| flu | ens_fm | 0.729 | 0.898 | 1.055 |
| flu | ens_node_fm | 0.710 | 0.866 | 1.033 |
| flu | cells | 5412 | 5412 | 5412 |
| dengue | naive | 1.000 | 1.251 | 1.478 |
| dengue | lightgbm | 0.778 | 1.032 | 1.184 |
| dengue | chronos | 0.688 | 0.887 | 1.034 |
| dengue | timesfm | 0.785 | 1.007 | 1.223 |
| dengue | neural_ode | 0.729 | 0.876 | 1.130 |
| dengue | neural_ode_tuned | 0.719 | 0.888 | 1.192 |
| dengue | ens_fm | 0.724 | 0.914 | 1.100 |
| dengue | ens_node_fm | 0.697 | 0.875 | 1.092 |
| dengue | cells | 1404 | 1404 | 1404 |

