# Benchmarks (Step 1 baselines)

Machine: Apple M5 laptop, macOS 26.6.2 (arm64), Python 3.11.18, NumPy/SciPy/pandas from `uv.lock`,
torch CPU. Measured 2026-12-11.

| ID | What | Target | Measured | How |
|---|---|---|---|---|
| B-1 | `rhs_numpy` single call, COVID (5 states) | < 50 µs median | **12.6 µs** | `timeit`, 5 × 10,000 calls, median |
| B-2 | `solve_ivp` 3 years (1,095 days), COVID, LSODA | < 1 s | **4.5 ms** (302 RHS evaluations) | wall clock, median of 5 |
| B-3 | `rhs` torch float64, batch 64, dengue | < 1 ms | **0.08 ms** | `torch.utils.benchmark.Timer.blocked_autorange` |
| B-4 | `build_panel` from a warm cache, 9 countries, 3 diseases | < 90 s; peak RSS < 1.5 GB | **3.7 s; 259 MB** | `/usr/bin/time -l make data-offline` |

Notes:
- B-4 includes streaming the 197 MB OWID file in 500k-row chunks (NFR-7).
- The first online `make data` took about 5.5 minutes, almost all of it waiting on Open-Meteo's
  per-minute rate limit (see `docs/decisions.md`). Later builds reuse the cache.
- NFR-5 is also asserted by `tests/unit/test_builder.py::test_nfr5_rhs_numpy_speed` (marked `slow`).
