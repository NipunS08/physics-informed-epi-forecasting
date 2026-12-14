# Lockdown confounding: what is the effect of stringency on transmission?

## 1. Lagged policy: case growth in weeks t+1..t+3 on stringency in week t

| specification (effect of +10 points) | all | without CHN | from 2020-06 |
|---|---|---|---|
| level 1: correlation only (no controls) | +0.015 [-0.012, +0.031] | +0.011 [-0.017, +0.028] | +0.010 [-0.015, +0.025] |
| level 2: + country and week fixed effects | +0.016 [-0.022, +0.030] | -0.011 [-0.044, +0.013] | +0.005 [-0.024, +0.029] |
| level 3: + recent growth, level, vaccination | +0.052 [+0.016, +0.064] | +0.008 [-0.016, +0.026] | +0.041 [+0.013, +0.062] |
| change 1: growth change on stringency change | -0.035 [-0.117, +0.005] | -0.094 [-0.131, -0.043] | -0.049 [-0.134, -0.020] |
| change 2: + country and week fixed effects | -0.008 [-0.106, +0.026] | -0.050 [-0.104, -0.001] | -0.033 [-0.121, +0.000] |
| change 3: + recent growth, level, vaccination | +0.030 [-0.026, +0.045] | +0.002 [-0.035, +0.032] | +0.021 [-0.031, +0.042] |
| country-weeks | 1287 | 1144 | 1215 |

Same, with the change of real-time beta over weeks t+1..t+3 as the outcome:

| specification (effect of +10 points) | all | without CHN | from 2020-06 |
|---|---|---|---|
| level 1: correlation only (no controls) | -0.001 [-0.012, +0.006] | -0.001 [-0.013, +0.007] | -0.000 [-0.011, +0.007] |
| level 2: + country and week fixed effects | -0.003 [-0.015, +0.009] | -0.000 [-0.013, +0.012] | -0.004 [-0.015, +0.008] |
| level 3: + recent growth, level, vaccination | +0.003 [-0.008, +0.011] | +0.002 [-0.008, +0.010] | +0.003 [-0.008, +0.011] |
| change 1: growth change on stringency change | -0.023 [-0.041, -0.010] | -0.025 [-0.037, -0.008] | -0.022 [-0.043, -0.008] |
| change 2: + country and week fixed effects | -0.014 [-0.030, -0.001] | -0.012 [-0.024, +0.006] | -0.013 [-0.030, +0.002] |
| change 3: + recent growth, level, vaccination | -0.010 [-0.019, +0.007] | +0.001 [-0.011, +0.016] | -0.008 [-0.018, +0.008] |
| country-weeks | 1233 | 1096 | 1215 |

## 2. Event study (weekly case growth vs the other countries)

**tightening** (17 events); growth change, weeks +1..+4 minus -4..-1: -0.058 [-0.321, +0.172]

| weeks from event | growth vs other countries |
|---|---|
| -6 | -0.057 |
| -5 | -0.060 |
| -4 | 0.068 |
| -3 | -0.134 |
| -2 | -0.127 |
| -1 | 0.047 |
| +0 | 0.191 |
| +1 | 0.045 |
| +2 | -0.022 |
| +3 | 0.086 |
| +4 | 0.018 |
| +5 | 0.128 |
| +6 | 0.059 |
| +7 | 0.065 |
| +8 | 0.078 |

**loosening** (14 events); growth change, weeks +1..+4 minus -4..-1: +0.107 [-0.010, +0.227]

| weeks from event | growth vs other countries |
|---|---|
| -6 | 0.052 |
| -5 | 0.027 |
| -4 | -0.243 |
| -3 | -0.168 |
| -2 | -0.139 |
| -1 | -0.040 |
| +0 | 0.076 |
| +1 | 0.043 |
| +2 | -0.097 |
| +3 | -0.143 |
| +4 | -0.042 |
| +5 | 0.077 |
| +6 | -0.099 |
| +7 | -0.103 |
| +8 | -0.078 |

## 3. IV-style (instrument: other countries' mean stringency that week)

2SLS effect of +10 points: +0.0629; first-stage F = 743.3 (country fixed effects, recent growth and vaccination; no week effects, since the instrument is mostly a common shock).

## 4. What the network learned (partial effect of the stringency input)

| period | mean change in log beta per +10 points | range over seeds | share of country-weeks lower |
|---|---|---|---|
| all | +0.0162 | +0.0112 to +0.0209 | 0.11 |
| 2020 | +0.0119 | +0.0053 to +0.0201 | 0.18 |
| 2021 | +0.0137 | +0.0092 to +0.0183 | 0.10 |
| 2022 | +0.0221 | +0.0180 to +0.0241 | 0.07 |

