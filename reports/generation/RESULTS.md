# Generation-time-aware cross-disease transfer

Generation times (days):

| source | covid | flu | dengue |
|---|---|---|---|
| model | 11.5 | 18.0 | 36.3 |
| literature | 5.0 | 3.2 | 16.0 |

## Dev period: choosing the source (mean leave-one-out score)

| model | covid | flu | dengue | mean |
|---|---|---|---|---|
| Step 7 ODE, trained on the disease | 1.106 | 0.763 | 1.017 | 0.962 |
| + generation time (model), trained on the disease | 1.108 | 0.766 | 0.961 | 0.945 |
| + generation time (published), trained on the disease | 1.113 | 0.769 | 1.000 | 0.961 |
| Step 7 ODE, never saw the disease | 1.595 | 1.537 | 1.341 | 1.491 |
| + generation time (model), never saw the disease | 1.040 | 1.085 | 1.513 | 1.213 |
| + generation time (published), never saw the disease | 1.001 | 0.955 | 2.027 | 1.328 |
| no physics, never saw the disease | 1.398 | 1.028 | 1.038 | 1.155 |
| dev cells | 1998 | 360 | 253 |  |

Chosen: **+ generation time (model), never saw the disease**.

## Test period

Relative MAE vs naive (test):

| disease | Step 7 ODE, trained on the disease | + generation time (model), trained on the disease | Step 7 ODE, never saw the disease | + generation time (model), never saw the disease | no physics, never saw the disease | cells |
|---|---|---|---|---|---|---|
| covid | 1.123 | 1.118 | 1.305 | 1.123 | 1.202 | 4546 |
| flu | 0.785 | 0.771 | 1.722 | 1.432 | 0.969 | 5423 |
| dengue | 0.782 | 0.781 | 0.998 | 1.112 | 0.862 | 1404 |

Ratios (95% block-bootstrap intervals; < 1: the first is better):

| comparison | covid | flu | dengue |
|---|---|---|---|
| generation time / Step 7, never saw it | 0.860 [0.82, 0.95] | 0.831 [0.72, 0.99] | 1.114 [1.05, 1.18] |
| generation time / no physics, never saw it | 0.934 [0.88, 1.12] | 1.477 [1.27, 1.69] | 1.290 [1.15, 1.48] |
| Step 7 / no physics, never saw it (as Step 7) | 1.086 [1.03, 1.23] | 1.777 [1.59, 1.97] | 1.158 [1.04, 1.31] |
| generation time / Step 7, trained on it | 0.996 [0.99, 1.00] | 0.982 [0.97, 0.99] | 0.999 [0.97, 1.03] |
| never saw it / trained on it, generation time | 1.004 [0.87, 1.53] | 1.858 [1.51, 2.22] | 1.423 [1.26, 1.64] |

Few-shot dengue (pretrained on COVID and flu, used as is; test):

| weeks of dengue history | Step 7 ODE | + generation time | Chronos | from scratch | generation time / Step 7 | cells |
|---|---|---|---|---|---|---|
| 8 | 1.005 | 1.112 | 0.909 | 1.357 | 1.106 [1.04, 1.18] | 1404 |
| 26 | 0.998 | 1.104 | 0.946 | 1.187 | 1.107 [1.05, 1.17] | 1404 |
