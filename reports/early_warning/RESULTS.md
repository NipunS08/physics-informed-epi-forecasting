# Early warning: does real-time beta(t) warn of peaks and upturns?

## Real-time beta peak before each test-period case peak

| disease | peaks | median weeks beta peak leads | IQR | share >= 2 weeks |
|---|---|---|---|---|
| covid | 45 | 4 | 1 to 9 | 0.71 |
| dengue | 36 | 9 | 3 to 13 | 0.89 |
| flu | 151 | 8 | 4 to 12 | 0.86 |

## Horizon 4 weeks

### Will a peak come within 4 weeks? (test weeks)

| disease | model | AUC | Brier skill | weeks x countries | events |
|---|---|---|---|---|---|
| covid | case trend | 0.736 | 0.102 | 440 | 153 |
| covid | beta | 0.485 | -0.021 | 440 | 153 |
| covid | case trend + beta | 0.730 | 0.101 | 440 | 153 |
| covid | case trend + season/weather | 0.735 | 0.105 | 440 | 153 |
| covid | case trend + season/weather + beta | 0.733 | 0.096 | 440 | 153 |
| covid | single signal: deceleration (-acc) | 0.480 | - | 440 | 153 |
| covid | single signal: beta falling (-db2) | 0.566 | - | 440 | 153 |
| covid | single signal: beta expected to fall (-b_fwd) | 0.492 | - | 440 | 153 |
| flu | case trend | 0.761 | 0.146 | 2296 | 487 |
| flu | beta | 0.597 | 0.016 | 2296 | 487 |
| flu | case trend + beta | 0.758 | 0.146 | 2296 | 487 |
| flu | case trend + season/weather | 0.757 | 0.143 | 2296 | 487 |
| flu | case trend + season/weather + beta | 0.755 | 0.143 | 2296 | 487 |
| flu | single signal: deceleration (-acc) | 0.603 | - | 2296 | 487 |
| flu | single signal: beta falling (-db2) | 0.536 | - | 2296 | 487 |
| flu | single signal: beta expected to fall (-b_fwd) | 0.580 | - | 2296 | 487 |
| dengue | case trend | 0.491 | -0.048 | 614 | 100 |
| dengue | beta | 0.657 | 0.027 | 614 | 100 |
| dengue | case trend + beta | 0.628 | -0.022 | 614 | 100 |
| dengue | case trend + season/weather | 0.674 | 0.020 | 614 | 100 |
| dengue | case trend + season/weather + beta | 0.677 | 0.005 | 614 | 100 |
| dengue | single signal: deceleration (-acc) | 0.518 | - | 614 | 100 |
| dengue | single signal: beta falling (-db2) | 0.695 | - | 614 | 100 |
| dengue | single signal: beta expected to fall (-b_fwd) | 0.564 | - | 614 | 100 |

AUC gain from adding beta (95% block-bootstrap interval):

| disease | beta added to case trend | beta added to case trend + season/weather |
|---|---|---|
| covid | -0.006 [-0.032, +0.016] | -0.002 [-0.026, +0.016] |
| flu | -0.003 [-0.012, +0.007] | -0.001 [-0.010, +0.007] |
| dengue | +0.137 [+0.016, +0.251] | +0.003 [-0.029, +0.032] |

Warning before each test-period peak (20% false-alarm threshold):

| disease | model | share of peaks warned 1+ weeks ahead | median lead (weeks) | peaks |
|---|---|---|---|---|
| covid | case trend | 0.38 | 2.0 | 45 |
| covid | case trend + beta | 0.42 | 2.0 | 45 |
| covid | case trend + season/weather | 0.49 | 2.0 | 45 |
| covid | case trend + season/weather + beta | 0.44 | 2.5 | 45 |
| flu | case trend | 0.67 | 6.0 | 157 |
| flu | case trend + beta | 0.68 | 6.0 | 157 |
| flu | case trend + season/weather | 0.67 | 6.0 | 157 |
| flu | case trend + season/weather + beta | 0.68 | 6.0 | 157 |
| dengue | case trend | 0.44 | 6.0 | 32 |
| dengue | case trend + beta | 0.59 | 4.0 | 32 |
| dengue | case trend + season/weather | 0.69 | 5.0 | 32 |
| dengue | case trend + season/weather + beta | 0.72 | 6.0 | 32 |

### Will an upturn come within 4 weeks? (test weeks)

| disease | model | AUC | Brier skill | weeks x countries | events |
|---|---|---|---|---|---|
| covid | case trend | 0.618 | -0.373 | 740 | 147 |
| covid | beta | 0.454 | -0.043 | 740 | 147 |
| covid | case trend + beta | 0.619 | -0.391 | 740 | 147 |
| covid | case trend + season/weather | 0.627 | -0.376 | 740 | 147 |
| covid | case trend + season/weather + beta | 0.635 | -0.415 | 740 | 147 |
| covid | single signal: acceleration (acc) | 0.552 | - | 740 | 147 |
| covid | single signal: beta rising (db2) | 0.494 | - | 740 | 147 |
| covid | single signal: beta expected to rise (b_fwd) | 0.478 | - | 740 | 147 |
| flu | case trend | 0.655 | 0.044 | 2956 | 575 |
| flu | beta | 0.671 | 0.058 | 2956 | 575 |
| flu | case trend + beta | 0.696 | 0.070 | 2956 | 575 |
| flu | case trend + season/weather | 0.720 | 0.087 | 2956 | 575 |
| flu | case trend + season/weather + beta | 0.716 | 0.080 | 2956 | 575 |
| flu | single signal: acceleration (acc) | 0.468 | - | 2956 | 575 |
| flu | single signal: beta rising (db2) | 0.619 | - | 2956 | 575 |
| flu | single signal: beta expected to rise (b_fwd) | 0.675 | - | 2956 | 575 |
| dengue | case trend | 0.684 | 0.019 | 615 | 42 |
| dengue | beta | 0.778 | 0.011 | 615 | 42 |
| dengue | case trend + beta | 0.727 | -0.025 | 615 | 42 |
| dengue | case trend + season/weather | 0.793 | 0.071 | 615 | 42 |
| dengue | case trend + season/weather + beta | 0.776 | -0.010 | 615 | 42 |
| dengue | single signal: acceleration (acc) | 0.339 | - | 615 | 42 |
| dengue | single signal: beta rising (db2) | 0.754 | - | 615 | 42 |
| dengue | single signal: beta expected to rise (b_fwd) | 0.354 | - | 615 | 42 |

AUC gain from adding beta (95% block-bootstrap interval):

| disease | beta added to case trend | beta added to case trend + season/weather |
|---|---|---|
| covid | +0.001 [-0.019, +0.021] | +0.009 [-0.021, +0.040] |
| flu | +0.041 [+0.009, +0.068] | -0.004 [-0.018, +0.009] |
| dengue | +0.043 [-0.035, +0.126] | -0.017 [-0.068, +0.017] |

## Horizon 8 weeks

### Will a peak come within 8 weeks? (test weeks)

| disease | model | AUC | Brier skill | weeks x countries | events |
|---|---|---|---|---|---|
| covid | case trend | 0.682 | 0.103 | 439 | 247 |
| covid | beta | 0.464 | -0.045 | 439 | 247 |
| covid | case trend + beta | 0.672 | 0.105 | 439 | 247 |
| covid | case trend + season/weather | 0.678 | 0.107 | 439 | 247 |
| covid | case trend + season/weather + beta | 0.656 | 0.034 | 439 | 247 |
| covid | single signal: deceleration (-acc) | 0.399 | - | 439 | 247 |
| covid | single signal: beta falling (-db2) | 0.476 | - | 439 | 247 |
| covid | single signal: beta expected to fall (-b_fwd) | 0.467 | - | 439 | 247 |
| flu | case trend | 0.768 | 0.209 | 2281 | 883 |
| flu | beta | 0.599 | 0.027 | 2281 | 883 |
| flu | case trend + beta | 0.765 | 0.210 | 2281 | 883 |
| flu | case trend + season/weather | 0.766 | 0.208 | 2281 | 883 |
| flu | case trend + season/weather + beta | 0.762 | 0.206 | 2281 | 883 |
| flu | single signal: deceleration (-acc) | 0.593 | - | 2281 | 883 |
| flu | single signal: beta falling (-db2) | 0.476 | - | 2281 | 883 |
| flu | single signal: beta expected to fall (-b_fwd) | 0.536 | - | 2281 | 883 |
| dengue | case trend | 0.610 | -0.007 | 657 | 197 |
| dengue | beta | 0.585 | -0.016 | 657 | 197 |
| dengue | case trend + beta | 0.604 | -0.026 | 657 | 197 |
| dengue | case trend + season/weather | 0.660 | 0.048 | 657 | 197 |
| dengue | case trend + season/weather + beta | 0.671 | 0.034 | 657 | 197 |
| dengue | single signal: deceleration (-acc) | 0.530 | - | 657 | 197 |
| dengue | single signal: beta falling (-db2) | 0.667 | - | 657 | 197 |
| dengue | single signal: beta expected to fall (-b_fwd) | 0.568 | - | 657 | 197 |

AUC gain from adding beta (95% block-bootstrap interval):

| disease | beta added to case trend | beta added to case trend + season/weather |
|---|---|---|
| covid | -0.010 [-0.037, +0.017] | -0.021 [-0.066, +0.034] |
| flu | -0.003 [-0.015, +0.006] | -0.004 [-0.012, +0.004] |
| dengue | -0.006 [-0.079, +0.069] | +0.011 [-0.017, +0.036] |

Warning before each test-period peak (20% false-alarm threshold):

| disease | model | share of peaks warned 1+ weeks ahead | median lead (weeks) | peaks |
|---|---|---|---|---|
| covid | case trend | 0.71 | 4.0 | 45 |
| covid | case trend + beta | 0.82 | 4.0 | 45 |
| covid | case trend + season/weather | 0.78 | 4.0 | 45 |
| covid | case trend + season/weather + beta | 0.80 | 5.0 | 45 |
| flu | case trend | 0.76 | 7.0 | 157 |
| flu | case trend + beta | 0.71 | 7.0 | 157 |
| flu | case trend + season/weather | 0.73 | 7.0 | 157 |
| flu | case trend + season/weather + beta | 0.74 | 7.0 | 157 |
| dengue | case trend | 0.61 | 6.5 | 36 |
| dengue | case trend + beta | 0.61 | 5.0 | 36 |
| dengue | case trend + season/weather | 0.64 | 6.0 | 36 |
| dengue | case trend + season/weather + beta | 0.75 | 7.0 | 36 |

### Will an upturn come within 8 weeks? (test weeks)

| disease | model | AUC | Brier skill | weeks x countries | events |
|---|---|---|---|---|---|
| covid | case trend | 0.599 | -0.257 | 737 | 262 |
| covid | beta | 0.472 | -0.045 | 737 | 262 |
| covid | case trend + beta | 0.621 | -0.312 | 737 | 262 |
| covid | case trend + season/weather | 0.619 | -0.254 | 737 | 262 |
| covid | case trend + season/weather + beta | 0.645 | -0.316 | 737 | 262 |
| covid | single signal: acceleration (acc) | 0.574 | - | 737 | 262 |
| covid | single signal: beta rising (db2) | 0.576 | - | 737 | 262 |
| covid | single signal: beta expected to rise (b_fwd) | 0.545 | - | 737 | 262 |
| flu | case trend | 0.642 | 0.044 | 2935 | 1005 |
| flu | beta | 0.651 | 0.065 | 2935 | 1005 |
| flu | case trend + beta | 0.686 | 0.087 | 2935 | 1005 |
| flu | case trend + season/weather | 0.717 | 0.123 | 2935 | 1005 |
| flu | case trend + season/weather + beta | 0.712 | 0.114 | 2935 | 1005 |
| flu | single signal: acceleration (acc) | 0.480 | - | 2935 | 1005 |
| flu | single signal: beta rising (db2) | 0.604 | - | 2935 | 1005 |
| flu | single signal: beta expected to rise (b_fwd) | 0.654 | - | 2935 | 1005 |
| dengue | case trend | 0.737 | 0.204 | 681 | 85 |
| dengue | beta | 0.708 | 0.062 | 681 | 85 |
| dengue | case trend + beta | 0.686 | 0.110 | 681 | 85 |
| dengue | case trend + season/weather | 0.767 | 0.172 | 681 | 85 |
| dengue | case trend + season/weather + beta | 0.760 | 0.102 | 681 | 85 |
| dengue | single signal: acceleration (acc) | 0.316 | - | 681 | 85 |
| dengue | single signal: beta rising (db2) | 0.702 | - | 681 | 85 |
| dengue | single signal: beta expected to rise (b_fwd) | 0.402 | - | 681 | 85 |

AUC gain from adding beta (95% block-bootstrap interval):

| disease | beta added to case trend | beta added to case trend + season/weather |
|---|---|---|
| covid | +0.023 [-0.006, +0.048] | +0.026 [-0.011, +0.059] |
| flu | +0.045 [+0.017, +0.075] | -0.005 [-0.014, +0.006] |
| dengue | -0.051 [-0.120, +0.001] | -0.008 [-0.040, +0.020] |

