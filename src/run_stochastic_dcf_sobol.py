"""
Paper 2 (IJOMFA) Stochastic Techno-Economic DCF, Sobol Sensitivity, and
Break-Even Frontier Analysis under Malaysia's July 2025 TNB RP4 Tariffs
and Singapore Commercial Rates.

Anchored strictly to simulated 8,760-hr dynamic energy savings, official
1 July 2025 TNB RP4 & Q3 2025 SP Group tariffs, Turner & Townsend (2025)
Singapore-to-Kuala Lumpur construction cost benchmarking (2.29x), and
pre-tax / after-tax / terminal-value / tariff-escalation robustness checks.
"""
import json
import os
import numpy as np
from scipy.stats import qmc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9.0,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 7.6,
    "axes.linewidth": 0.75,
    "grid.linewidth": 0.4,
    "grid.alpha": 0.45,
})

# =====================================================================
# 1. VERIFIED OFFICIAL TARIFF PARAMETERS (1 JULY 2025 TNB RP4 & SG)
# =====================================================================
TNB_LV_GEN = 0.2703 + 0.0883 + 0.1482  # RM 0.5068 / kWh
TNB_MV_GEN_E = 0.2983                  # RM 0.2983 / kWh
TNB_MV_GEN_MD = 29.43 + 59.84          # RM 89.27 / kW / month
SG_COMM_RATE = 0.90                    # RM 0.90 / kWh (SGD 0.277/kWh excl. 9% GST at RM 3.25/SGD)

# Cross-border construction cost ratio (Turner & Townsend GCMI 2025: USD 3,104 vs 1,354 / m2)
SG_GCMI_RATIO = 3104.0 / 1354.0        # 2.2925x
SG_CONSERVATIVE_RATIO = 1.50           # Conservative coating-retrofit local multiplier

# Simulated 8,760-hr dynamic energy and peak cooling savings
R_GRID = np.array([0.88, 0.90, 0.92, 0.94])
SUBANG_7D_A_E = np.array([26.53, 27.28, 28.02, 28.76])
SUBANG_7D_A_P = np.array([9.7, 10.0, 10.26, 10.5])      # We/m2
SUBANG_7D_B_E = np.array([6.96, 7.70, 8.44, 9.18])
SUBANG_7D_B_P = np.array([2.5, 2.8, 3.0, 3.2])
SUBANG_7D_C_E = np.array([1.63, 2.38, 3.12, 3.85])
SUBANG_7D_C_P = np.array([0.6, 0.8, 1.1, 1.3])

SUBANG_5D_A_E = np.array([21.3, 21.9, 22.53, 23.1])
SUBANG_5D_A_P = np.array([9.6, 9.9, 10.15, 10.4])
SUBANG_5D_B_E = np.array([5.6, 6.2, 6.79, 7.4])
SUBANG_5D_B_P = np.array([2.5, 2.8, 3.05, 3.3])

SENAI_7D_A_E = np.array([23.3, 24.0, 24.6, 25.3])
SENAI_7D_A_P = np.array([8.9, 9.2, 9.45, 9.7])
SENAI_7D_B_E = np.array([6.2, 6.85, 7.5, 8.2])
SENAI_7D_B_P = np.array([2.6, 2.85, 3.1, 3.4])

CHANGI_7D_A_E = np.array([20.4, 21.0, 21.6, 22.2])
CHANGI_7D_B_E = np.array([5.7, 6.3, 6.9, 7.5])


def dcf_horizon(
    annual_sav_rm,
    capex_rm,
    repaint_rm,
    wash_rm,
    repaint_yr=6,
    rate=0.08,
    horizon=10,
    salvage_prorata=False,
    tariff_real_esc=0.0,
):
    """Pre-tax real lifecycle NPV (RM/m2) and simple payback (yr)."""
    years = np.arange(1, horizon + 1, dtype=float)
    sav_stream = annual_sav_rm * ((1.0 + tariff_real_esc) ** (years - 1.0))
    cfs = sav_stream - wash_rm
    last_rep_yr = 0
    if repaint_yr < horizon:
        for yr in range(int(repaint_yr), horizon, int(repaint_yr)):
            cfs[yr - 1] -= repaint_rm
            last_rep_yr = yr
    if salvage_prorata and last_rep_yr > 0:
        rem_frac = max(0.0, (last_rep_yr + repaint_yr - horizon) / float(repaint_yr))
        cfs[-1] += rem_frac * repaint_rm
    npv = -capex_rm + float(np.sum(cfs / ((1.0 + rate) ** years)))
    spp = capex_rm / annual_sav_rm if annual_sav_rm > 0 else np.inf
    return npv, spp


def dcf_after_tax(
    annual_sav_rm,
    capex_rm,
    repaint_rm,
    wash_rm,
    tax_rate=0.24,
    at_wacc=0.065,
    repaint_yr=6,
    horizon=10,
    expensed_capex=True,
):
    """After-tax corporate DCF under LHDN ITA 1967 Section 33(1)(c) maintenance
    expensing (expensed_capex=True) or 10-year straight-line capital allowance
    (expensed_capex=False, with Year 6 repaint & annual wash expensed)."""
    years = np.arange(1, horizon + 1, dtype=float)
    net_op_at = (annual_sav_rm - wash_rm) * (1.0 - tax_rate)
    cfs = np.full(horizon, net_op_at, dtype=float)
    if repaint_yr < horizon:
        for yr in range(int(repaint_yr), horizon, int(repaint_yr)):
            cfs[yr - 1] -= repaint_rm * (1.0 - tax_rate)
    if expensed_capex:
        # Routine recoating expensed in Year 0 (tax shield realised at Year 1 or Year 0;
        # matching instantaneous deduction yields -(1 - tax_rate) * capex_rm)
        cf0 = -capex_rm * (1.0 - tax_rate)
    else:
        # Capitalised initial CapEx depreciated straight-line over 10 years
        cf0 = -capex_rm
        cfs += (capex_rm / float(horizon)) * tax_rate
    return cf0 + float(np.sum(cfs / ((1.0 + at_wacc) ** years)))


def annual_bill_savings(e_kwh, p_we, tariff_mode, md_coinc=1.0, afa_rm=0.0):
    if tariff_mode == "TNB_LV":
        return e_kwh * (TNB_LV_GEN + afa_rm)
    elif tariff_mode == "TNB_MV":
        energy_part = e_kwh * (TNB_MV_GEN_E + afa_rm)
        md_part = (p_we / 1000.0) * TNB_MV_GEN_MD * 12.0 * md_coinc
        return energy_part + md_part
    elif tariff_mode == "SG_COMM":
        return e_kwh * SG_COMM_RATE
    raise ValueError(tariff_mode)


# =====================================================================
# DETERMINISTIC BASELINE & SENSITIVITY ROBUSTNESS CHECKS
# =====================================================================
parity_checks = {}
for mode, md, lbl in [
    ("TNB_LV", 0.0, "Subang_7d_A_LV"),
    ("TNB_MV", 0.0, "Subang_7d_A_MV0"),
    ("TNB_MV", 0.5, "Subang_7d_A_MV50"),
    ("TNB_MV", 1.0, "Subang_7d_A_MV100"),
]:
    sav = annual_bill_savings(28.02, 10.26, mode, md)
    npv, spp = dcf_horizon(sav, 68.0, 45.0, 1.00, repaint_yr=6, rate=0.08)
    parity_checks[lbl] = {"annual_sav": round(sav, 2), "spp": round(spp, 2), "npv": round(npv, 2)}

for mode, md, lbl in [
    ("TNB_LV", 0.0, "Subang_7d_B_LV"),
    ("TNB_MV", 0.5, "Subang_7d_B_MV50"),
    ("TNB_MV", 1.0, "Subang_7d_B_MV100"),
]:
    sav = annual_bill_savings(8.44, 3.0, mode, md)
    npv, spp = dcf_horizon(sav, 20.0, 15.0, 0.75, repaint_yr=6, rate=0.08)
    parity_checks[lbl] = {"annual_sav": round(sav, 2), "spp": round(spp, 2), "npv": round(npv, 2)}

for mode, md, lbl in [
    ("TNB_LV", 0.0, "Subang_7d_C_LV"),
    ("TNB_MV", 0.5, "Subang_7d_C_MV50"),
    ("TNB_MV", 1.0, "Subang_7d_C_MV100"),
]:
    sav = annual_bill_savings(3.12, 1.1, mode, md)
    npv, spp = dcf_horizon(sav, 20.0, 15.0, 0.75, repaint_yr=6, rate=0.08)
    parity_checks[lbl] = {"annual_sav": round(sav, 2), "spp": round(spp, 2), "npv": round(npv, 2)}

# Subang 5d & Senai 7d Case A
for lbl, ev, pv, mode, md in [
    ("Subang_5d_A_LV", 22.53, 10.15, "TNB_LV", 0.0),
    ("Subang_5d_A_MV50", 22.53, 10.15, "TNB_MV", 0.5),
    ("Subang_5d_A_MV100", 22.53, 10.15, "TNB_MV", 1.0),
    ("Senai_7d_A_LV", 24.60, 9.45, "TNB_LV", 0.0),
    ("Senai_7d_A_MV50", 24.60, 9.45, "TNB_MV", 0.5),
    ("Senai_7d_A_MV100", 24.60, 9.45, "TNB_MV", 1.0),
]:
    sav = annual_bill_savings(ev, pv, mode, md)
    npv, spp = dcf_horizon(sav, 68.0, 45.0, 1.00, repaint_yr=6, rate=0.08)
    parity_checks[lbl] = {"annual_sav": round(sav, 2), "spp": round(spp, 2), "npv": round(npv, 2)}

# Singapore Changi: 1.0x MY cost parity (tariff-isolation benchmark) vs 1.5x conservative local vs 2.29x GCMI parity
sav_sg_a = annual_bill_savings(21.6, 7.6, "SG_COMM")
sav_sg_b = annual_bill_savings(6.9, 2.5, "SG_COMM")
sav_sg_c = annual_bill_savings(2.6, 0.9, "SG_COMM")
for mult, tag in [(1.0, "Parity1x"), (1.5, "Local1_5x"), (SG_GCMI_RATIO, "GCMI2_29x")]:
    npv_a, spp_a = dcf_horizon(sav_sg_a, 68.0 * mult, 45.0 * mult, 1.00 * mult, repaint_yr=6, rate=0.08)
    npv_b, spp_b = dcf_horizon(sav_sg_b, 20.0 * mult, 15.0 * mult, 0.75 * mult, repaint_yr=6, rate=0.08)
    parity_checks[f"Changi_7d_A_{tag}"] = {"annual_sav": round(sav_sg_a, 2), "spp": round(spp_a, 2), "npv": round(npv_a, 2)}
    parity_checks[f"Changi_7d_B_{tag}"] = {"annual_sav": round(sav_sg_b, 2), "spp": round(spp_b, 2), "npv": round(npv_b, 2)}
npv_sg_c, spp_sg_c = dcf_horizon(sav_sg_c, 20.0, 15.0, 0.75, repaint_yr=6, rate=0.08)
parity_checks["Changi_7d_C_Parity1x"] = {"annual_sav": round(sav_sg_c, 2), "spp": round(spp_sg_c, 2), "npv": round(npv_sg_c, 2)}

# Structural Finance Robustness Checks (After-Tax, Residual Value, 12-Yr Cycle, +2% Real Tariff Escalation)
sav_lv = annual_bill_savings(28.02, 10.26, "TNB_LV", 0.0)
sav_mv100 = annual_bill_savings(28.02, 10.26, "TNB_MV", 1.0)
robustness_checks = {
    "Subang_7d_A_LV": {
        "base_pretax_10yr_8pct": round(dcf_horizon(sav_lv, 68.0, 45.0, 1.00, 6, 0.08, 10)[0], 2),
        "aftertax_expensed_8pct_24Tc": round(dcf_after_tax(sav_lv, 68.0, 45.0, 1.00, 0.24, 0.08, 6, 10, True), 2),
        "aftertax_expensed_6_5pct_24Tc": round(dcf_after_tax(sav_lv, 68.0, 45.0, 1.00, 0.24, 0.065, 6, 10, True), 2),
        "aftertax_capitalised_8pct_24Tc": round(dcf_after_tax(sav_lv, 68.0, 45.0, 1.00, 0.24, 0.08, 6, 10, False), 2),
        "aftertax_capitalised_6_5pct_24Tc": round(dcf_after_tax(sav_lv, 68.0, 45.0, 1.00, 0.24, 0.065, 6, 10, False), 2),
        "prorata_residual_10yr_8pct": round(dcf_horizon(sav_lv, 68.0, 45.0, 1.00, 6, 0.08, 10, salvage_prorata=True)[0], 2),
        "two_cycle_12yr_8pct": round(dcf_horizon(sav_lv, 68.0, 45.0, 1.00, 6, 0.08, 12)[0], 2),
        "real_tariff_esc_2pct_10yr_8pct": round(dcf_horizon(sav_lv, 68.0, 45.0, 1.00, 6, 0.08, 10, tariff_real_esc=0.02)[0], 2),
    },
    "Subang_7d_A_MV100": {
        "base_pretax_10yr_8pct": round(dcf_horizon(sav_mv100, 68.0, 45.0, 1.00, 6, 0.08, 10)[0], 2),
        "aftertax_expensed_8pct_24Tc": round(dcf_after_tax(sav_mv100, 68.0, 45.0, 1.00, 0.24, 0.08, 6, 10, True), 2),
        "aftertax_expensed_6_5pct_24Tc": round(dcf_after_tax(sav_mv100, 68.0, 45.0, 1.00, 0.24, 0.065, 6, 10, True), 2),
        "aftertax_capitalised_8pct_24Tc": round(dcf_after_tax(sav_mv100, 68.0, 45.0, 1.00, 0.24, 0.08, 6, 10, False), 2),
        "aftertax_capitalised_6_5pct_24Tc": round(dcf_after_tax(sav_mv100, 68.0, 45.0, 1.00, 0.24, 0.065, 6, 10, False), 2),
        "prorata_residual_10yr_8pct": round(dcf_horizon(sav_mv100, 68.0, 45.0, 1.00, 6, 0.08, 10, salvage_prorata=True)[0], 2),
        "two_cycle_12yr_8pct": round(dcf_horizon(sav_mv100, 68.0, 45.0, 1.00, 6, 0.08, 12)[0], 2),
        "real_tariff_esc_2pct_10yr_8pct": round(dcf_horizon(sav_mv100, 68.0, 45.0, 1.00, 6, 0.08, 10, tariff_real_esc=0.02)[0], 2),
    },
    "Changi_7d_A_Local1_5x": {
        "base_pretax_10yr_8pct": round(dcf_horizon(sav_sg_a, 102.0, 67.5, 1.50, 6, 0.08, 10)[0], 2),
        "aftertax_expensed_6_5pct_17Tc": round(dcf_after_tax(sav_sg_a, 102.0, 67.5, 1.50, 0.17, 0.065, 6, 10, True), 2),
        "prorata_residual_10yr_8pct": round(dcf_horizon(sav_sg_a, 102.0, 67.5, 1.50, 6, 0.08, 10, salvage_prorata=True)[0], 2),
        "two_cycle_12yr_8pct": round(dcf_horizon(sav_sg_a, 102.0, 67.5, 1.50, 6, 0.08, 12)[0], 2),
    },
}

# =====================================================================
# 2. 10,000-RUN MONTE CARLO STOCHASTIC DCF SIMULATION
# =====================================================================
rng = np.random.default_rng(20270218)
N_MC = 10000


def run_mc_scenario(e_arr, p_arr, tariff_mode, case_type, md_dist_type="uniform", cost_mult_tri=None):
    r_samp = rng.triangular(0.88, 0.92, 0.94, N_MC)
    e_samp = np.interp(r_samp, R_GRID, e_arr)
    p_samp = np.interp(r_samp, R_GRID, p_arr) if p_arr is not None else np.zeros(N_MC)

    if case_type == "A":
        capex = rng.triangular(58.0, 68.0, 82.0, N_MC)
        repaint_ratio = rng.uniform(0.60, 0.72, N_MC)
        repaint = capex * repaint_ratio
        wash = rng.uniform(0.50, 1.50, N_MC)
    else:  # Case B incremental over aged white
        capex = rng.triangular(14.0, 20.0, 28.0, N_MC)
        repaint_ratio = rng.uniform(0.65, 0.80, N_MC)
        repaint = capex * repaint_ratio
        wash = rng.uniform(0.35, 1.15, N_MC)

    if cost_mult_tri is not None:
        cm = rng.triangular(cost_mult_tri[0], cost_mult_tri[1], cost_mult_tri[2], N_MC)
        capex = capex * cm
        repaint = repaint * cm
        wash = wash * cm

    hurdle = rng.triangular(0.06, 0.08, 0.11, N_MC)
    afa = rng.triangular(-0.02, 0.00, 0.06, N_MC) if tariff_mode != "SG_COMM" else np.zeros(N_MC)
    rep_yr = np.rint(rng.triangular(4.0, 6.0, 10.0, N_MC)).astype(int)

    if tariff_mode == "TNB_MV":
        if md_dist_type == "afternoon":
            md_c = rng.triangular(0.60, 0.85, 1.00, N_MC)
        else:
            md_c = rng.uniform(0.00, 1.00, N_MC)
    else:
        md_c = np.zeros(N_MC)

    npvs = np.empty(N_MC)
    spps = np.empty(N_MC)
    for i in range(N_MC):
        sav = annual_bill_savings(e_samp[i], p_samp[i], tariff_mode, md_c[i], afa[i])
        npvs[i], spps[i] = dcf_horizon(sav, capex[i], repaint[i], wash[i], rep_yr[i], hurdle[i], 10)

    return {
        "npvs": npvs,
        "spps": spps,
        "mean": round(float(np.mean(npvs)), 2),
        "std": round(float(np.std(npvs)), 2),
        "p10": round(float(np.percentile(npvs, 10)), 2),
        "p50": round(float(np.percentile(npvs, 50)), 2),
        "p90": round(float(np.percentile(npvs, 90)), 2),
        "prob_pos": round(float(np.mean(npvs > 0.0) * 100.0), 1),
        "prob_trap": round(float(np.mean((spps <= 5.0) & (npvs < 0.0)) * 100.0), 1),
        "median_spp": round(float(np.median(spps)), 2),
    }


# Keep original 9 scenarios in exact seed order for full backward reproducibility,
# then append the 2 Singapore local-cost scenarios (Triangular 1.50, 1.85, 2.29x MY cost)
mc_results = {
    "Subang_A_LV": run_mc_scenario(SUBANG_7D_A_E, SUBANG_7D_A_P, "TNB_LV", "A"),
    "Subang_A_MV_Mixed": run_mc_scenario(SUBANG_7D_A_E, SUBANG_7D_A_P, "TNB_MV", "A", "uniform"),
    "Subang_A_MV_Peak": run_mc_scenario(SUBANG_7D_A_E, SUBANG_7D_A_P, "TNB_MV", "A", "afternoon"),
    "Subang_5d_A_MV_Peak": run_mc_scenario(SUBANG_5D_A_E, SUBANG_5D_A_P, "TNB_MV", "A", "afternoon"),
    "Senai_A_MV_Peak": run_mc_scenario(SENAI_7D_A_E, SENAI_7D_A_P, "TNB_MV", "A", "afternoon"),
    "Changi_A_SG": run_mc_scenario(CHANGI_7D_A_E, None, "SG_COMM", "A"),
    "Subang_B_LV": run_mc_scenario(SUBANG_7D_B_E, SUBANG_7D_B_P, "TNB_LV", "B"),
    "Subang_B_MV_Peak": run_mc_scenario(SUBANG_7D_B_E, SUBANG_7D_B_P, "TNB_MV", "B", "afternoon"),
    "Changi_B_SG": run_mc_scenario(CHANGI_7D_B_E, None, "SG_COMM", "B"),
    "Changi_A_SG_Local": run_mc_scenario(CHANGI_7D_A_E, None, "SG_COMM", "A", cost_mult_tri=(1.50, 1.85, 2.29)),
    "Changi_B_SG_Local": run_mc_scenario(CHANGI_7D_B_E, None, "SG_COMM", "B", cost_mult_tri=(1.50, 1.85, 2.29)),
}

# =====================================================================
# 3. SALTELLI (2010) SOBOL VARIANCE-BASED SENSITIVITY ANALYSIS
#    Subang 7-day Case A under TNB MV (full MD range 0-1)
# =====================================================================
def eval_subang_mv_a(X):
    md_c, rep_y, cap, hurdle, wash, afa, r_sol = [X[:, j] for j in range(7)]
    e_val = np.interp(r_sol, R_GRID, SUBANG_7D_A_E)
    p_val = np.interp(r_sol, R_GRID, SUBANG_7D_A_P)
    sav = e_val * (TNB_MV_GEN_E + afa) + (p_val / 1000.0) * TNB_MV_GEN_MD * 12.0 * md_c
    rep_cost = (45.0 / 68.0) * cap
    rep_int = np.rint(rep_y).astype(int)
    yrs = np.arange(1, 11, dtype=float)[None, :]
    disc = (1.0 + hurdle[:, None]) ** (-yrs)
    pv_net = np.sum((sav - wash)[:, None] * disc, axis=1)
    rep_mask = ((yrs < 10) & ((yrs % rep_int[:, None]) == 0)).astype(float)
    pv_rep = np.sum(rep_cost[:, None] * rep_mask * disc, axis=1)
    return -cap + pv_net - pv_rep


def sample_unit_to_params(U):
    X = np.empty_like(U)
    X[:, 0] = U[:, 0]
    X[:, 1] = 4.0 + U[:, 1] * 6.0
    X[:, 2] = 58.0 + U[:, 2] * 24.0
    X[:, 3] = 0.06 + U[:, 3] * 0.05
    X[:, 4] = 0.50 + U[:, 4] * 1.00
    X[:, 5] = -0.02 + U[:, 5] * 0.08
    X[:, 6] = 0.88 + U[:, 6] * 0.06
    return X


N_SOB = 32768
k_dim = 7
sobol_sampler = qmc.Sobol(d=2 * k_dim, scramble=True, seed=20270218)
U_qmc = sobol_sampler.random_base2(m=15)
A = sample_unit_to_params(U_qmc[:, :k_dim])
B = sample_unit_to_params(U_qmc[:, k_dim:])
fA = eval_subang_mv_a(A)
fB = eval_subang_mv_a(B)
var_y = np.var(np.concatenate([fA, fB]))

param_names = [
    "MD Coincidence ($\\phi_{\\mathrm{MD}}$)",
    "Repaint Interval ($L_{\\mathrm{rep}}$)",
    "Turnkey CapEx",
    "Pre-Tax Real Hurdle ($r$)",
    "Annual Wash O&M",
    "Monthly AFA Shift",
    "Weathered $R_{\\mathrm{solar}}$",
]
param_keys = ["MD_coinc", "Repaint_yr", "CapEx", "Hurdle_r", "Wash_OM", "AFA", "R_solar"]
S1 = []
ST = []
for j in range(k_dim):
    ABj = A.copy()
    ABj[:, j] = B[:, j]
    fABj = eval_subang_mv_a(ABj)
    s1_j = np.mean(fB * (fABj - fA)) / var_y
    st_j = 0.5 * np.mean((fA - fABj) ** 2) / var_y
    S1.append(max(0.0, float(s1_j)))
    ST.append(max(0.0, float(st_j)))

sobol_summary = {
    k: {"S1": round(s1, 4), "ST": round(st, 4)} for k, s1, st in zip(param_keys, S1, ST)
}

base_x = [1.0, 6.0, 68.0, 0.08, 1.00, 0.00, 0.92]
base_npv = float(eval_subang_mv_a(np.array([base_x]))[0])
bounds_tornado = [
    ("MD Coincidence (0% to 100%)", 0, 0.0, 1.0),
    ("Repaint Interval (4 to 10 yr)", 1, 4.0, 10.0),
    ("Turnkey CapEx (RM 82 to 58)", 2, 82.0, 58.0),
    ("Pre-Tax Real Hurdle (11% to 6%)", 3, 0.11, 0.06),
    ("Annual Wash O&M (RM 1.50 to 0.50)", 4, 1.50, 0.50),
    ("AFA Surcharge (-2 to +6 sen)", 5, -0.02, 0.06),
    ("Weathered $R_{\\mathrm{solar}}$ (0.88 to 0.94)", 6, 0.88, 0.94),
]
tornado_data = []
for lbl, idx, lo_v, hi_v in bounds_tornado:
    x_lo = base_x.copy(); x_lo[idx] = lo_v
    x_hi = base_x.copy(); x_hi[idx] = hi_v
    n_lo = float(eval_subang_mv_a(np.array([x_lo]))[0])
    n_hi = float(eval_subang_mv_a(np.array([x_hi]))[0])
    tornado_data.append({"label": lbl, "low": round(n_lo, 2), "high": round(n_hi, 2), "span": round(abs(n_hi - n_lo), 2)})

# =====================================================================
# 4. ZERO-NPV BREAK-EVEN CAPEX & MD COINCIDENCE FRONTIERS
# =====================================================================
def max_capex_for_zero_npv(annual_sav, wash, repaint_yr, rate=0.08, repaint_ratio=45.0 / 68.0, horizon=10):
    years = np.arange(1, horizon + 1, dtype=float)
    pv_net_sav = float(np.sum((annual_sav - wash) / ((1.0 + rate) ** years)))
    rep_factor = 0.0
    if repaint_yr < horizon:
        for yr in range(int(repaint_yr), horizon, int(repaint_yr)):
            rep_factor += repaint_ratio / ((1.0 + rate) ** yr)
    return pv_net_sav / (1.0 + rep_factor)


rep_horizons = [4, 5, 6, 7, 8, 9, 10]
capex_frontiers = {}
for lbl, mode, md, e_v, p_v, w_v in [
    ("TNB LV General", "TNB_LV", 0.0, 28.02, 10.26, 1.00),
    ("TNB MV 50% MD", "TNB_MV", 0.5, 28.02, 10.26, 1.00),
    ("TNB MV 100% MD", "TNB_MV", 1.0, 28.02, 10.26, 1.00),
    ("Singapore Comm.", "SG_COMM", 0.0, 21.60, 7.6, 1.00),
    ("Singapore Comm. (SG Wash)", "SG_COMM", 0.0, 21.60, 7.6, 1.50),
]:
    sav = annual_bill_savings(e_v, p_v, mode, md)
    capex_frontiers[lbl] = [round(max_capex_for_zero_npv(sav, w_v, r), 2) for r in rep_horizons]


def min_md_coinc(e_val, p_val, capex, repaint, wash, rep_yr=6, rate=0.08):
    years = np.arange(1, 11, dtype=float)
    pv_factor = float(np.sum(1.0 / ((1.0 + rate) ** years)))
    pv_rep = sum(repaint / ((1.0 + rate) ** yr) for yr in range(rep_yr, 10, rep_yr))
    req_sav = (capex + pv_rep) / pv_factor + wash
    e_sav = e_val * TNB_MV_GEN_E
    full_md_sav = (p_val / 1000.0) * TNB_MV_GEN_MD * 12.0
    return (req_sav - e_sav) / full_md_sav


min_md_summary = {
    "Subang_7d_CaseA_R092": round(min_md_coinc(28.02, 10.26, 68.0, 45.0, 1.00) * 100.0, 1),
    "Subang_5d_CaseA_R092": round(min_md_coinc(22.53, 10.15, 68.0, 45.0, 1.00) * 100.0, 1),
    "Senai_7d_CaseA_R092": round(min_md_coinc(24.6, 9.45, 68.0, 45.0, 1.00) * 100.0, 1),
    "Subang_7d_CaseB_R092": round(min_md_coinc(8.44, 3.0, 20.0, 15.0, 0.75) * 100.0, 1),
    "Subang_5d_CaseB_R092": round(min_md_coinc(6.79, 3.05, 20.0, 15.0, 0.75) * 100.0, 1),
}

# Break-even Singapore local-cost multiplier (scaling CapEx, repaint, wash proportionally)
sg_be_mult_a = round(
    (sav_sg_a * float(np.sum(1.0 / (1.08 ** np.arange(1, 11)))))
    / (68.0 + 45.0 / (1.08 ** 6) + 1.00 * float(np.sum(1.0 / (1.08 ** np.arange(1, 11))))),
    3,
)
sg_be_mult_b = round(
    (sav_sg_b * float(np.sum(1.0 / (1.08 ** np.arange(1, 11)))))
    / (20.0 + 15.0 / (1.08 ** 6) + 0.75 * float(np.sum(1.0 / (1.08 ** np.arange(1, 11))))),
    3,
)

out_json = {
    "parity_checks": parity_checks,
    "robustness_checks": robustness_checks,
    "sg_breakeven_cost_multiplier": {"CaseA": sg_be_mult_a, "CaseB": sg_be_mult_b},
    "mc_summary": {k: {mk: mv for mk, mv in v.items() if mk not in ("npvs", "spps")} for k, v in mc_results.items()},
    "sobol_summary": sobol_summary,
    "tornado_data": tornado_data,
    "capex_frontiers_yr4_to_10": capex_frontiers,
    "min_md_coincidence_pct": min_md_summary,
}
with open(os.path.join(BASE_DIR, "results", "paper2_summary.json"), "w") as f:
    json.dump(out_json, f, indent=2)
print(json.dumps(out_json, indent=2))

# =====================================================================
# FIGURE 1: Simple Payback vs 10-Year NPV Decision Trap
# =====================================================================
fig, ax = plt.subplots(figsize=(6.9, 4.35), dpi=300)

# Colour-coded by tariff/cost category for clean, uncluttered labels
points = [
    # (short_label, spp, npv, color, marker, group_key)
    ("SG 7d Bare", 3.5, 27.4, "#00897B", "s", "sg_par"),
    ("KL 7d Bare", 3.5, 26.8, "#1B5E8A", "o", "my_mv100"),
    ("KL 5d Bare", 3.9, 15.0, "#1B5E8A", "^", "my_mv100"),
    ("JB 7d Bare", 3.9, 14.1, "#1B5E8A", "D", "my_mv100"),
    ("SG 7d Aged W", 3.2, 7.2, "#00897B", "s", "sg_par"),
    ("KL 7d Aged W", 3.5, 4.0, "#1B5E8A", "o", "my_mv100"),
    ("KL 7d Aged W (LV)", 4.7, -5.8, "#C62828", "^", "my_trap"),
    ("KL 7d Aged W (MV 50%)", 4.8, -6.8, "#C62828", "D", "my_trap"),
    ("KL 7d Bare (LV)", 4.8, -7.8, "#C62828", "o", "my_trap"),
    ("SG 7d Aged W (1.5x)", 4.8, -10.1, "#7C3AED", "P", "sg_loc"),
    ("KL 7d Bare (MV 50%)", 4.9, -10.1, "#C62828", "s", "my_trap"),
    ("JB 7d Bare (LV)", 5.5, -19.4, "#C62828", "v", "my_trap"),
    ("SG 7d Bare (1.5x)", 5.2, -24.2, "#7C3AED", "P", "sg_loc"),
    ("KL 7d Fresh W (MV 100%)", 9.5, -20.3, "#6B7280", "X", "case_c"),
]

# Shade viable and false-positive trap quadrants
ax.axvspan(2.0, 5.0, ymin=0.0, ymax=(0 - (-34)) / (43 - (-34)), color="#FEE2E2", alpha=0.52, zorder=0)
ax.axvspan(2.0, 5.0, ymin=(0 - (-34)) / (43 - (-34)), ymax=1.0, color="#DCFCE7", alpha=0.42, zorder=0)
ax.axhline(0, color="black", linewidth=0.95, zorder=2)
ax.axvline(5.0, color="#374151", linewidth=0.95, linestyle="--", zorder=2)

# Carefully placed non-overlapping absolute label coordinates (zero crossing leader lines)
label_pos = {
    "SG 7d Bare": (5.18, 30.8, "left"),
    "KL 7d Bare": (5.18, 24.5, "left"),
    "KL 5d Bare": (5.18, 18.2, "left"),
    "JB 7d Bare": (5.18, 11.8, "left"),
    "SG 7d Aged W": (2.15, 11.5, "left"),
    "KL 7d Aged W": (2.15, 4.0, "left"),
    "KL 7d Aged W (LV)": (2.15, -4.0, "left"),
    "KL 7d Bare (LV)": (2.15, -10.8, "left"),
    "SG 7d Aged W (1.5x)": (2.15, -18.2, "left"),
    "KL 7d Aged W (MV 50%)": (5.45, -5.2, "left"),
    "KL 7d Bare (MV 50%)": (5.45, -11.5, "left"),
    "JB 7d Bare (LV)": (6.15, -18.5, "left"),
    "SG 7d Bare (1.5x)": (6.15, -25.2, "left"),
    "KL 7d Fresh W (MV 100%)": (8.95, -14.2, "center"),
}

for lbl, spp, npv, col, mk, _ in points:
    ax.scatter([spp], [npv], color=col, marker=mk, s=50, zorder=5, edgecolors="white", linewidths=0.6)
    tx, ty, ha = label_pos[lbl]
    ax.annotate(
        lbl,
        xy=(spp, npv),
        xytext=(tx, ty),
        ha=ha,
        va="center",
        fontsize=7.3,
        color="#111827",
        arrowprops=dict(arrowstyle="-", color="#6B7280", lw=0.55, shrinkA=2, shrinkB=3.5),
        zorder=6,
    )

# Clean legend in open top-right quadrant
from matplotlib.lines import Line2D
legend_handles = [
    Line2D([0], [0], marker="o", color="w", label="Malaysia TNB MV 100% MD", markerfacecolor="#1B5E8A", markersize=6.8),
    Line2D([0], [0], marker="s", color="w", label="Singapore (1.0x MY Parity Cost)", markerfacecolor="#00897B", markersize=6.5),
    Line2D([0], [0], marker="o", color="w", label="Malaysia TNB LV / MV 50% MD", markerfacecolor="#C62828", markersize=6.8),
    Line2D([0], [0], marker="P", color="w", label="Singapore (1.5x Local Cost)", markerfacecolor="#7C3AED", markersize=7.2),
    Line2D([0], [0], marker="X", color="w", label="Fresh-White Case C Premium", markerfacecolor="#6B7280", markersize=7.0),
]
ax.legend(handles=legend_handles, loc="upper right", frameon=True, framealpha=0.95, fontsize=7.2, title="Market & Cost Regime", title_fontsize=7.5)

ax.text(2.12, -31.2, "False-Positive Payback Trap\n(SPP <= 5 yr but 10-yr NPV < 0)", fontsize=7.8, fontweight="bold", color="#991B1B")
ax.text(2.12, 36.2, "Viable Investment Zone\n(SPP <= 5 yr and 10-yr NPV > 0)", fontsize=7.8, fontweight="bold", color="#166534")
ax.text(5.12, 2.2, "5-Year Payback Hurdle", fontsize=7.5, color="#374151")

ax.set_xlabel("Simple Payback Period (Years)")
ax.set_ylabel("10-Year Pre-Tax Real NPV at 8% Hurdle (RM m$^{-2}$)")
ax.set_title("Simple Payback Period Versus 10-Year Lifecycle NPV (6-Year Repaint Horizon)")
ax.set_xlim(2.0, 10.5)
ax.set_ylim(-34, 43)
ax.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "ijomfa_fig1_payback_npv_trap.png"), dpi=300, bbox_inches="tight")
plt.close()

# =====================================================================
# FIGURE 2: 10,000-Run Monte Carlo NPV Distributions
# =====================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.45), dpi=300)

for key, lbl, col, ls in [
    ("Changi_A_SG", f"SG Parity Cost ({mc_results['Changi_A_SG']['prob_pos']}% > 0)", "#00897B", "-"),
    ("Changi_A_SG_Local", f"SG Local Cost ({mc_results['Changi_A_SG_Local']['prob_pos']}% > 0)", "#7C3AED", "--"),
    ("Subang_A_MV_Peak", f"KL TNB MV Peak ({mc_results['Subang_A_MV_Peak']['prob_pos']}% > 0)", "#1B5E8A", "-"),
    ("Subang_A_MV_Mixed", f"KL TNB MV Mixed ({mc_results['Subang_A_MV_Mixed']['prob_pos']}% > 0)", "#D97706", "-"),
    ("Subang_A_LV", f"KL TNB LV Gen. ({mc_results['Subang_A_LV']['prob_pos']}% > 0)", "#C62828", "-"),
]:
    vals = mc_results[key]["npvs"]
    hist, edges = np.histogram(vals, bins=45, density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    ax1.plot(centers, hist, color=col, linewidth=1.55, linestyle=ls, label=lbl)
    ax1.fill_between(centers, hist, color=col, alpha=0.11)

ax1.axvline(0, color="black", linewidth=0.9, linestyle="--")
ax1.set_xlabel("10-Year Pre-Tax Real NPV (RM m$^{-2}$)")
ax1.set_ylabel("Probability Density")
ax1.set_title("(a) Case A Full Bare-Metal Retrofit")
ax1.set_xlim(-125, 75)
ax1.set_ylim(0, 0.064)
ax1.grid(True)
ax1.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.4)

for key, lbl, col, ls in [
    ("Changi_B_SG", f"SG Parity Cost ({mc_results['Changi_B_SG']['prob_pos']}% > 0)", "#00897B", "-"),
    ("Changi_B_SG_Local", f"SG Local Cost ({mc_results['Changi_B_SG_Local']['prob_pos']}% > 0)", "#7C3AED", "--"),
    ("Subang_B_MV_Peak", f"KL TNB MV Peak ({mc_results['Subang_B_MV_Peak']['prob_pos']}% > 0)", "#1B5E8A", "-"),
    ("Subang_B_LV", f"KL TNB LV Gen. ({mc_results['Subang_B_LV']['prob_pos']}% > 0)", "#C62828", "-"),
]:
    vals = mc_results[key]["npvs"]
    hist, edges = np.histogram(vals, bins=45, density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    ax2.plot(centers, hist, color=col, linewidth=1.55, linestyle=ls, label=lbl)
    ax2.fill_between(centers, hist, color=col, alpha=0.12)

ax2.axvline(0, color="black", linewidth=0.9, linestyle="--")
ax2.set_xlabel("10-Year Pre-Tax Real NPV (RM m$^{-2}$)")
ax2.set_ylabel("Probability Density")
ax2.set_title("(b) Case B Aged-White Upgrade")
ax2.set_xlim(-42, 26)
ax2.set_ylim(0, 0.115)
ax2.grid(True)
ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.4)

plt.tight_layout(pad=1.2, w_pad=2.0)
plt.savefig(os.path.join(OUT_DIR, "ijomfa_fig2_monte_carlo.png"), dpi=300, bbox_inches="tight")
plt.close()

# =====================================================================
# FIGURE 3: Sobol Sensitivity Indices & Tornado Chart
# =====================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.4), dpi=300)

order = np.argsort(ST)
y_pos = np.arange(len(param_names))
ax1.barh(y_pos - 0.17, [S1[i] for i in order], height=0.32, color="#1B5E8A", label="First-Order ($S_i$)")
ax1.barh(y_pos + 0.17, [ST[i] for i in order], height=0.32, color="#00897B", label="Total-Order ($S_{Ti}$)")
for yi, i in enumerate(order):
    ax1.text(ST[i] + 0.015, yi + 0.17, f"{ST[i]:.2f}", va="center", fontsize=7.1)
ax1.set_yticks(y_pos)
ax1.set_yticklabels([param_names[i] for i in order], fontsize=7.5)
ax1.set_xlabel("Sobol Variance Index (-)")
ax1.set_title("(a) Sobol Decomposition (KL 7d TNB MV)")
ax1.set_xlim(0, 0.72)
ax1.grid(True, axis="x")
ax1.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.1)

t_sorted = sorted(tornado_data, key=lambda d: d["span"])
yt = np.arange(len(t_sorted))
for yi, d in enumerate(t_sorted):
    lo_val = min(d["low"], d["high"])
    hi_val = max(d["low"], d["high"])
    if lo_val < base_npv:
        ax2.barh(yi, base_npv - lo_val, left=lo_val, height=0.52, color="#C62828", alpha=0.85,
                 label="Downside Swing" if yi == len(t_sorted) - 1 else None)
    if hi_val > base_npv:
        ax2.barh(yi, hi_val - base_npv, left=base_npv, height=0.52, color="#1B5E8A", alpha=0.85,
                 label="Upside Swing" if yi == len(t_sorted) - 1 else None)
ax2.axvline(base_npv, color="black", linewidth=0.9)
ax2.axvline(0, color="#6B7280", linewidth=0.8, linestyle="--")
ax2.set_yticks(yt)
ax2.set_yticklabels([d["label"] for d in t_sorted], fontsize=7.0)
ax2.set_xlabel("10-Year Pre-Tax Real NPV (RM m$^{-2}$)")
ax2.set_title(f"(b) Tornado Swing (Base +RM {base_npv:.1f})")
ax2.set_xlim(-55, 68)
ax2.grid(True, axis="x")
ax2.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.9, bbox_to_anchor=(0.01, 0.04))

plt.tight_layout(pad=1.2, w_pad=2.0)
plt.savefig(os.path.join(OUT_DIR, "ijomfa_fig3_sobol_tornado.png"), dpi=300, bbox_inches="tight")
plt.close()

# =====================================================================
# FIGURE 4: Zero-NPV Managerial Break-Even Frontiers
# =====================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.5), dpi=300)

# Plot thick solid blue (TNB MV 100% MD) underneath and dashed hollow-square teal (Singapore Comm.) on top
# so both nearly overlapping frontiers (RM 86.9 vs RM 87.3 at Yr 6) are unmistakably visible!
ax1.plot(rep_horizons, capex_frontiers["TNB MV 100% MD"], "-o", color="#1B5E8A", linewidth=2.8, markersize=6.6, zorder=3, label="TNB MV 100% MD")
ax1.plot(rep_horizons, capex_frontiers["Singapore Comm."], "--s", color="#00BFA5", linewidth=1.55, markersize=4.4,
         markerfacecolor="white", markeredgewidth=1.4, zorder=4, label="Singapore Comm.")
ax1.plot(rep_horizons, capex_frontiers["TNB LV General"], "--^", color="#D97706", linewidth=1.6, markersize=4.8, zorder=3, label="TNB LV General")
ax1.plot(rep_horizons, capex_frontiers["TNB MV 50% MD"], ":D", color="#C62828", linewidth=1.6, markersize=4.2, zorder=3, label="TNB MV 50% MD")

ax1.annotate(
    "MV 100% & SG nearly coincide\n(RM 86.9 vs RM 87.3 at Yr 6)",
    xy=(6.0, 87.1),
    xytext=(5.15, 75.5),
    fontsize=6.4,
    color="#1E3A5F",
    ha="left",
    arrowprops=dict(arrowstyle="->", color="#1E3A5F", lw=0.65),
    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#CBD5E1", alpha=0.9),
)

ax1.axhline(68.0, color="black", linewidth=0.85, linestyle="-.")
ax1.text(5.35, 69.8, "Malaysia Base CapEx (RM 68)", fontsize=6.7)
ax1.axhline(102.0, color="#7C3AED", linewidth=0.9, linestyle="--")
ax1.text(4.08, 104.0, "SG 1.5x Local CapEx (RM 102 / SGD 31.4)", fontsize=6.6, color="#5B21B6")
ax1.set_xlabel("Coating Repainting Interval (Years)")
ax1.set_ylabel("Max Viable Turnkey CapEx (RM m$^{-2}$)")
ax1.set_title("(a) CapEx Ceiling (8% Hurdle, 66.2% Repaint)")
ax1.set_xticks(rep_horizons)
ax1.set_ylim(35, 136)
ax1.grid(True)
ax1.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.7)

r_mesh = np.linspace(0.86, 0.96, 60)
md_mesh = np.linspace(0.0, 1.0, 60)
R_M, MD_M = np.meshgrid(r_mesh, md_mesh)
NPV_M = np.zeros_like(R_M)
slope_e = (28.76 - 26.53) / (0.94 - 0.88)
slope_p = (10.5 - 9.7) / (0.94 - 0.88)
for i in range(R_M.shape[0]):
    for j in range(R_M.shape[1]):
        ev = 28.02 + slope_e * (R_M[i, j] - 0.92)
        pv = 10.26 + slope_p * (R_M[i, j] - 0.92)
        sav = annual_bill_savings(ev, pv, "TNB_MV", MD_M[i, j])
        NPV_M[i, j], _ = dcf_horizon(sav, 68.0, 45.0, 1.00, 6, 0.08)

cf = ax2.contourf(R_M, MD_M * 100.0, NPV_M, levels=np.linspace(-50, 35, 18), cmap="RdYlGn", alpha=0.85)
cs = ax2.contour(R_M, MD_M * 100.0, NPV_M, levels=[0.0], colors="black", linewidths=1.8)
ax2.clabel(cs, fmt="NPV = 0", fontsize=7.5)
cbar = fig.colorbar(cf, ax=ax2, pad=0.02)
cbar.set_label("10-Yr NPV (RM m$^{-2}$)", fontsize=7.6)
cbar.ax.tick_params(labelsize=7.0)
ax2.set_xlabel("Sustained Weathered Solar Reflectance, $R_{\\mathrm{solar}}$ (-)")
ax2.set_ylabel("TNB MV Afternoon MD Coincidence (%)")
ax2.set_title("(b) Zero-NPV Frontier (KL 7-Day Case A)")
ax2.grid(True, alpha=0.3)

plt.tight_layout(pad=1.2, w_pad=2.0)
plt.savefig(os.path.join(OUT_DIR, "ijomfa_fig4_frontiers.png"), dpi=300, bbox_inches="tight")
plt.close()
print("Saved all 4 IJOMFA figures successfully.")
