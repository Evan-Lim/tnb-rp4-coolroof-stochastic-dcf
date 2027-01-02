# TNB RP4 Industrial Cool-Roof Stochastic DCF & Sobol Model

Reproducible financial modelling and sensitivity analysis code accompanying the manuscript:

> *Tariff-Driven Lifecycle Valuation of Industrial Cool-Roof Retrofits in Malaysia and Singapore* (submitted to the *International Journal of Management, Finance and Accounting*, MMU Press).

## Overview

This repository provides the deterministic and stochastic discounted cash flow (DCF) engine evaluating commercial and industrial cool-roof retrofits under Peninsular Malaysia's **1 July 2025 TNB Regulatory Period 4 (RP4)** unbundled non-domestic electricity tariffs and Singapore commercial electricity rates:

1. **Three-Comparator Pre-Tax Real Lifecycle DCF Engine** separating Case A (full bare-metal retrofit), Case B (incremental upgrade over aged cool-roof white), and Case C (planned-selection incremental upgrade over fresh cool-roof white) over a 10-year constant-2025-real horizon at an 8% pre-tax real corporate hurdle rate, paired with structural robustness checks for after-tax corporate cash flows (24% Malaysia LHDN Section 33(1)(c) maintenance expensing vs. 10-year capitalisation; 17% Singapore CIT), pro-rata Year 10 residual value, 12-year two-cycle horizons, and +2% annual real tariff escalation.
2. **Cross-Border Singapore Local-Cost Benchmarking** contrasting a 1.0× Malaysian cost-parity tariff-isolation benchmark against Singapore local contractor cost multipliers (1.5× conservative, 2.29× Turner & Townsend GCMI 2025 parity, and stochastic `Triangular(1.50, 1.85, 2.29)`).
3. **10,000-Iteration Monte Carlo Simulation** (seeded deterministically with `20270218`) quantifying NPV probability distributions and the false-positive simple payback trap across all 11 tariff, site, and cost regimes (110,000 total evaluations).
4. **Quasi-Monte Carlo Saltelli (2010) Sobol Sensitivity Analysis** (294,912 evaluations from 32,768 scrambled Sobol pairs across 7 uncertain parameters) and deterministic tornado swings for the Subang 7-day TNB MV benchmark.
5. **Zero-NPV Break-Even Frontiers** computing bid-independent maximum viable turnkey CapEx ceilings (scaling periodic repainting proportionally at 66.2% of initial CapEx) and minimum TNB Medium Voltage Maximum Demand coincidence thresholds.

## Quick Start

```bash
pip install -r requirements.txt
python src/run_stochastic_dcf_sobol.py
```

Running the script deterministically regenerates `results/paper2_summary.json` and all four 300-DPI manuscript figures inside `figures/`.

## Repository Structure

```text
tnb-rp4-coolroof-stochastic-dcf/
├── src/
│   └── run_stochastic_dcf_sobol.py
├── results/
│   └── paper2_summary.json
├── docs/
│   └── tds_sku_audit.md
├── figures/
│   ├── ijomfa_fig1_payback_npv_trap.png
│   ├── ijomfa_fig2_monte_carlo.png
│   ├── ijomfa_fig3_sobol_tornado.png
│   └── ijomfa_fig4_frontiers.png
├── requirements.txt
├── LICENSE
└── README.md
```

## License

Released under the MIT License.
