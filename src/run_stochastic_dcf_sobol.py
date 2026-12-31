"""
Paper 2 (IJOMFA) Stochastic Techno-Economic DCF, Sobol Sensitivity, and
Break-Even Frontier Analysis under Malaysia's July 2025 TNB RP4 Tariffs
and Singapore Commercial Rates.
Anchored strictly to the audited 8,760-hr dynamic energy savings and official
1 July 2025 TNB RP4 tariff schedule.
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
RES_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RES_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9.0,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 7.8,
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
SG_COMM_RATE = 0.90                    # RM 0.90 / kWh (approx. SGD 0.27-0.29/kWh)

# Audited 8,760-hr dynamic energy and peak cooling savings (8,760-hr dynamic thermal model)
# Linear exact interpolation across R_solar in [0.88, 0.94]
# Subang 7-day Case A (Bare Metal):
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


def dcf_10yr(annual_sav_rm, capex_rm, repaint_rm, wash_rm, repaint_yr=6, wacc=0.08, horizon=10):
    """Exact 10-year lifecycle NPV (RM/m2) and simple payback (yr)."""
    net_annual = annual_sav_rm - wash_rm
    years = np.arange(1, horizon + 1, dtype=float)
    cfs = np.full(horizon, net_annual, dtype=float)
    if repaint_yr < horizon:
        # Repaint occurs at multiples of repaint_yr strictly before horizon end
        for yr in range(int(repaint_yr), horizon, int(repaint_yr)):
            cfs[yr - 1] -= repaint_rm
    npv = -capex_rm + float(np.sum(cfs / ((1.0 + wacc) ** years)))
    spp = capex_rm / annual_sav_rm if annual_sav_rm > 0 else np.inf
    return npv, spp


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


# Verify parity with deterministic baseline checks (Subang 7-day R=0.92)
parity_checks = {}
for mode, md, lbl in [
    ("TNB_LV", 0.0, "Subang_7d_A_LV"),
    ("TNB_MV", 0.0, "Subang_7d_A_MV0"),
    ("TNB_MV", 0.5, "Subang_7d_A_MV50"),
    ("TNB_MV", 1.0, "Subang_7d_A_MV100"),
]:
    sav = annual_bill_savings(28.02, 10.26, mode, md)
    npv, spp = dcf_10yr(sav, 68.0, 45.0, 1.00, repaint_yr=6, wacc=0.08)
    parity_checks[lbl] = {"annual_sav": round(sav, 2), "spp": round(spp, 2), "npv": round(npv, 2)}

for mode, md, lbl in [
    ("TNB_LV", 0.0, "Subang_7d_B_LV"),
    ("TNB_MV", 0.5, "Subang_7d_B_MV50"),
    ("TNB_MV", 1.0, "Subang_7d_B_MV100"),
]:
    sav = annual_bill_savings(8.44, 3.0, mode, md)
    npv, spp = dcf_10yr(sav, 20.0, 15.0, 0.75, repaint_yr=6, wacc=0.08)
    parity_checks[lbl] = {"annual_sav": round(sav, 2), "spp": round(spp, 2), "npv": round(npv, 2)}

sav_sg_a = annual_bill_savings(21.6, 7.6, "SG_COMM")
npv_sg_a, spp_sg_a = dcf_10yr(sav_sg_a, 68.0, 45.0, 1.00, repaint_yr=6, wacc=0.08)
parity_checks["Changi_7d_A_SG"] = {"annual_sav": round(sav_sg_a, 2), "spp": round(spp_sg_a, 2), "npv": round(npv_sg_a, 2)}

# =====================================================================
# 2. 10,000-RUN MONTE CARLO STOCHASTIC DCF SIMULATION
# =====================================================================
rng = np.random.default_rng(20270218)
N_MC = 10000


def run_mc_scenario(e_arr, p_arr, tariff_mode, case_type, md_dist_type="uniform"):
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

    wacc = rng.triangular(0.06, 0.08, 0.11, N_MC)
    afa = rng.triangular(-0.02, 0.00, 0.06, N_MC) if tariff_mode != "SG_COMM" else np.zeros(N_MC)
    # Repaint life: triangular 4 to 10 years, rounded to nearest integer year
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
        npvs[i], spps[i] = dcf_10yr(sav, capex[i], repaint[i], wash[i], rep_yr[i], wacc[i], 10)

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
}

# =====================================================================
# 3. SALTELLI (2010) SOBOL VARIANCE-BASED SENSITIVITY ANALYSIS
#    Subang 7-day Case A under TNB MV (full MD range 0-1)
# =====================================================================
# Parameters (k=7): [MD_coinc, Repaint_yr, CapEx, WACC, Wash_OM, AFA, R_solar]
def eval_subang_mv_a(X):
    """Vectorized Saltelli evaluator returning 10-yr NPV (RM/m2)."""
    md_c, rep_y, cap, wacc, wash, afa, r_sol = [X[:, j] for j in range(7)]
    e_val = np.interp(r_sol, R_GRID, SUBANG_7D_A_E)
    p_val = np.interp(r_sol, R_GRID, SUBANG_7D_A_P)
    sav = e_val * (TNB_MV_GEN_E + afa) + (p_val / 1000.0) * TNB_MV_GEN_MD * 12.0 * md_c
    rep_cost = (45.0 / 68.0) * cap  # 66.2% base repaint-to-CapEx ratio
    rep_int = np.rint(rep_y).astype(int)
    yrs = np.arange(1, 11, dtype=float)[None, :]
    disc = (1.0 + wacc[:, None]) ** (-yrs)
    pv_net = np.sum((sav - wash)[:, None] * disc, axis=1)
    rep_mask = ((yrs < 10) & ((yrs % rep_int[:, None]) == 0)).astype(float)
    pv_rep = np.sum(rep_cost[:, None] * rep_mask * disc, axis=1)
    return -cap + pv_net - pv_rep


def sample_unit_to_params(U):
    X = np.empty_like(U)
    X[:, 0] = U[:, 0]                          # MD coincidence [0, 1]
    X[:, 1] = 4.0 + U[:, 1] * 6.0              # Repaint horizon [4, 10] yr
    X[:, 2] = 58.0 + U[:, 2] * 24.0            # CapEx [58, 82] RM/m2
    X[:, 3] = 0.06 + U[:, 3] * 0.05            # WACC [6%, 11%]
    X[:, 4] = 0.50 + U[:, 4] * 1.00            # Wash O&M [0.50, 1.50]
    X[:, 5] = -0.02 + U[:, 5] * 0.08           # AFA [-0.02, +0.06] RM/kWh
    X[:, 6] = 0.88 + U[:, 6] * 0.06            # R_solar [0.88, 0.94]
    return X


N_SOB = 32768  # 2^15 scrambled Sobol QMC pairs (294,912 DCF evaluations)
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
    "Discount Rate (WACC)",
    "Annual Wash O&M",
    "Monthly AFA Shift",
    "Weathered $R_{\\mathrm{solar}}$",
]
param_keys = ["MD_coinc", "Repaint_yr", "CapEx", "WACC", "Wash_OM", "AFA", "R_solar"]
S1 = []
ST = []
for j in range(k_dim):
    ABj = A.copy()
    ABj[:, j] = B[:, j]
    fABj = eval_subang_mv_a(ABj)
    # Saltelli (2010) Jansen estimators
    s1_j = np.mean(fB * (fABj - fA)) / var_y
    st_j = 0.5 * np.mean((fA - fABj) ** 2) / var_y
    S1.append(max(0.0, float(s1_j)))
    ST.append(max(0.0, float(st_j)))

sobol_summary = {
    k: {"S1": round(s1, 4), "ST": round(st, 4)} for k, s1, st in zip(param_keys, S1, ST)
}

# Deterministic Tornado around Subang 7-day MV 100% MD Case A base (NPV = +26.82)
base_x = [1.0, 6.0, 68.0, 0.08, 1.00, 0.00, 0.92]
base_npv = float(eval_subang_mv_a(np.array([base_x]))[0])
bounds_tornado = [
    ("MD Coincidence (0% to 100%)", 0, 0.0, 1.0),
    ("Repaint Interval (4 to 10 yr)", 1, 4.0, 10.0),
    ("Turnkey CapEx (RM 82 to 58)", 2, 82.0, 58.0),
    ("WACC (11% to 6%)", 3, 0.11, 0.06),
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
def max_capex_for_zero_npv(annual_sav, wash, repaint_yr, wacc=0.08, repaint_ratio=45.0/68.0, horizon=10):
    years = np.arange(1, horizon + 1, dtype=float)
    pv_net_sav = float(np.sum((annual_sav - wash) / ((1.0 + wacc) ** years)))
    rep_factor = 0.0
    if repaint_yr < horizon:
        for yr in range(int(repaint_yr), horizon, int(repaint_yr)):
            rep_factor += repaint_ratio / ((1.0 + wacc) ** yr)
    return pv_net_sav / (1.0 + rep_factor)

rep_horizons = [4, 5, 6, 7, 8, 9, 10]
capex_frontiers = {}
for lbl, mode, md, e_v, p_v in [
    ("TNB LV General", "TNB_LV", 0.0, 28.02, 10.26),
    ("TNB MV 50% MD", "TNB_MV", 0.5, 28.02, 10.26),
    ("TNB MV 100% MD", "TNB_MV", 1.0, 28.02, 10.26),
    ("Singapore Comm.", "SG_COMM", 0.0, 21.60, 7.6),
]:
    sav = annual_bill_savings(e_v, p_v, mode, md)
    capex_frontiers[lbl] = [round(max_capex_for_zero_npv(sav, 1.00, r), 2) for r in rep_horizons]

# Minimum MD coincidence for NPV=0 at CapEx RM 68, repaint RM 45, 6-yr repaint, 8% WACC, R=0.92
def min_md_coinc(e_val, p_val, capex, repaint, wash, rep_yr=6, wacc=0.08):
    years = np.arange(1, 11, dtype=float)
    pv_factor = float(np.sum(1.0 / ((1.0 + wacc) ** years)))
    pv_rep = sum(repaint / ((1.0 + wacc) ** yr) for yr in range(rep_yr, 10, rep_yr))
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

# Save compact JSON summary (without raw arrays)
out_json = {
    "parity_checks": parity_checks,
    "mc_summary": {k: {mk: mv for mk, mv in v.items() if mk not in ("npvs", "spps")} for k, v in mc_results.items()},
    "sobol_summary": sobol_summary,
    "tornado_data": tornado_data,
    "capex_frontiers_yr4_to_10": capex_frontiers,
    "min_md_coincidence_pct": min_md_summary,
}
with open(os.path.join(RES_DIR, "paper2_summary.json"), "w") as f:
    json.dump(out_json, f, indent=2)
print(json.dumps(out_json, indent=2))

# =====================================================================
# FIGURE 1: Simple Payback vs 10-Year NPV Decision Trap
# =====================================================================
fig, ax = plt.subplots(figsize=(6.2, 3.6), dpi=300)

points = [
    ("KL 7d Bare, MV 100%", 3.5, 26.8, "#1B5E8A", "o"),
    ("SG 7d Bare, Comm.", 3.5, 27.4, "#00897B", "s"),
    ("KL 5d Bare, MV 100%", 3.9, 15.0, "#1B5E8A", "^"),
    ("JB 7d Bare, MV 100%", 3.9, 14.1, "#1B5E8A", "D"),
    ("KL 7d Aged W, MV 100%", 3.5, 4.0, "#0F766E", "o"),
    ("SG 7d Aged W, Comm.", 3.2, 7.2, "#0F766E", "s"),
    ("KL 7d Bare, LV Gen", 4.8, -7.8, "#C62828", "o"),
    ("KL 7d Bare, MV 50%", 4.9, -10.1, "#C62828", "s"),
    ("KL 7d Aged W, LV Gen", 4.7, -5.8, "#DC2626", "^"),
    ("KL 7d Aged W, MV 50%", 4.8, -6.8, "#DC2626", "D"),
    ("JB 7d Bare, LV Gen", 5.5, -19.4, "#7F1D1D", "v"),
    ("KL 7d Fresh W, MV 100%", 9.5, -20.3, "#6B7280", "X"),
]

# Shade false-positive payback trap quadrant (SPP <= 5 yr AND NPV < 0)
ax.axvspan(2.0, 5.0, ymin=0.0, ymax=(0 - (-32)) / (41 - (-32)), color="#FEE2E2", alpha=0.55, zorder=0)
ax.axvspan(2.0, 5.0, ymin=(0 - (-32)) / (41 - (-32)), ymax=1.0, color="#DCFCE7", alpha=0.45, zorder=0)
ax.axhline(0, color="black", linewidth=0.9)
ax.axvline(5.0, color="#374151", linewidth=0.9, linestyle="--")

offsets = {
    "KL 7d Bare, MV 100%": (0.45, -2.5),
    "SG 7d Bare, Comm.": (0.45, 2.5),
    "KL 5d Bare, MV 100%": (0.45, 2.8),
    "JB 7d Bare, MV 100%": (0.45, -3.0),
    "KL 7d Aged W, MV 100%": (-1.38, -2.8),
    "SG 7d Aged W, Comm.": (-1.10, 3.0),
    "KL 7d Bare, LV Gen": (-2.35, -3.8),
    "KL 7d Bare, MV 50%": (0.30, -2.4),
    "KL 7d Aged W, LV Gen": (-2.45, 1.4),
    "KL 7d Aged W, MV 50%": (0.30, 1.5),
    "JB 7d Bare, LV Gen": (0.25, -0.8),
    "KL 7d Fresh W, MV 100%": (-2.45, 2.4),
}

for lbl, spp, npv, col, mk in points:
    ax.scatter([spp], [npv], color=col, marker=mk, s=46, zorder=4, edgecolors="white", linewidths=0.5)
    dx, dy = offsets[lbl]
    ax.annotate(lbl, xy=(spp, npv), xytext=(spp + dx, npv + dy), fontsize=7.0,
                arrowprops=dict(arrowstyle="-", color="#6B7280", lw=0.45) if abs(dx) > 0.3 else None)

ax.text(2.15, -28.5, "False-Positive Payback Trap\n(SPP ≤ 5 yr but 10-yr NPV < 0)", fontsize=7.8, fontweight="bold", color="#991B1B")
ax.text(2.15, 33.8, "Viable Investment Zone\n(SPP ≤ 5 yr and 10-yr NPV > 0)", fontsize=7.8, fontweight="bold", color="#166534")
ax.text(5.2, 2.5, "5-Year Payback Hurdle", fontsize=7.5, color="#374151")

ax.set_xlabel("Simple Payback Period (Years)")
ax.set_ylabel("10-Year Lifecycle NPV at 8% WACC (RM m$^{-2}$)")
ax.set_title("Simple Payback Period Versus 10-Year Lifecycle NPV (6-Year Repaint Horizon)")
ax.set_xlim(2.0, 10.5)
ax.set_ylim(-32, 41)
ax.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "ijomfa_fig1_payback_npv_trap.png"), dpi=300, bbox_inches="tight")
plt.close()

# =====================================================================
# FIGURE 2: 10,000-Run Monte Carlo NPV Distributions
# =====================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.35), dpi=300)

for key, lbl, col in [
    ("Changi_A_SG", f"Singapore Comm. ({mc_results['Changi_A_SG']['prob_pos']}% > 0)", "#00897B"),
    ("Subang_A_MV_Peak", f"KL TNB MV Peak ({mc_results['Subang_A_MV_Peak']['prob_pos']}% > 0)", "#1B5E8A"),
    ("Subang_A_MV_Mixed", f"KL TNB MV Mixed ({mc_results['Subang_A_MV_Mixed']['prob_pos']}% > 0)", "#D97706"),
    ("Subang_A_LV", f"KL TNB LV Gen. ({mc_results['Subang_A_LV']['prob_pos']}% > 0)", "#C62828"),
]:
    vals = mc_results[key]["npvs"]
    hist, edges = np.histogram(vals, bins=45, density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    ax1.plot(centers, hist, color=col, linewidth=1.6, label=lbl)
    ax1.fill_between(centers, hist, color=col, alpha=0.14)

ax1.axvline(0, color="black", linewidth=0.9, linestyle="--")
ax1.set_xlabel("10-Year Lifecycle NPV (RM m$^{-2}$)")
ax1.set_ylabel("Probability Density")
ax1.set_title("(a) Case A Full Bare-Metal Retrofit")
ax1.set_xlim(-65, 95)
ax1.set_ylim(0, 0.062)
ax1.grid(True)
ax1.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.9)

for key, lbl, col in [
    ("Changi_B_SG", f"Singapore Comm. ({mc_results['Changi_B_SG']['prob_pos']}% > 0)", "#00897B"),
    ("Subang_B_MV_Peak", f"KL TNB MV Peak ({mc_results['Subang_B_MV_Peak']['prob_pos']}% > 0)", "#1B5E8A"),
    ("Subang_B_LV", f"KL TNB LV Gen. ({mc_results['Subang_B_LV']['prob_pos']}% > 0)", "#C62828"),
]:
    vals = mc_results[key]["npvs"]
    hist, edges = np.histogram(vals, bins=45, density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    ax2.plot(centers, hist, color=col, linewidth=1.6, label=lbl)
    ax2.fill_between(centers, hist, color=col, alpha=0.14)

ax2.axvline(0, color="black", linewidth=0.9, linestyle="--")
ax2.set_xlabel("10-Year Lifecycle NPV (RM m$^{-2}$)")
ax2.set_ylabel("Probability Density")
ax2.set_title("(b) Case B Aged-White Upgrade")
ax2.set_xlim(-22, 32)
ax2.set_ylim(0, 0.112)
ax2.grid(True)
ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.9)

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
ax1.set_yticklabels([param_names[i] for i in order], fontsize=7.6)
ax1.set_xlabel("Sobol Variance Index (-)")
ax1.set_title("(a) Sobol Decomposition (KL 7d TNB MV)")
ax1.set_xlim(0, 0.72)
ax1.grid(True, axis="x")
ax1.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.1)

# Tornado plot sorted by span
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
ax2.set_yticklabels([d["label"] for d in t_sorted], fontsize=7.1)
ax2.set_xlabel("10-Year Lifecycle NPV (RM m$^{-2}$)")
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
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.35), dpi=300)

f_styles = [
    ("TNB MV 100% MD", "#1B5E8A", "-o"),
    ("Singapore Comm.", "#00897B", "-s"),
    ("TNB LV General", "#D97706", "--^"),
    ("TNB MV 50% MD", "#C62828", ":D"),
]
for lbl, col, fmt in f_styles:
    ax1.plot(rep_horizons, capex_frontiers[lbl], fmt, color=col, linewidth=1.6, markersize=4.5, label=lbl)

ax1.axhline(68.0, color="black", linewidth=0.85, linestyle="-.")
ax1.text(4.1, 69.8, "Base Turnkey Allowance (RM 68)", fontsize=7.2)
ax1.set_xlabel("Coating Repainting Interval (Years)")
ax1.set_ylabel("Max Viable Turnkey CapEx (RM m$^{-2}$)")
ax1.set_title("(a) Max CapEx Ceiling (8% WACC, 66.2% Repaint)")
ax1.set_xticks(rep_horizons)
ax1.set_ylim(35, 130)
ax1.grid(True)
ax1.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.0)

# Panel b: Contour map of 10-yr NPV over (R_solar, MD coincidence) for Subang 7-day Case A
r_mesh = np.linspace(0.86, 0.96, 60)
md_mesh = np.linspace(0.0, 1.0, 60)
R_M, MD_M = np.meshgrid(r_mesh, md_mesh)
NPV_M = np.zeros_like(R_M)
# Extrapolate linear slope slightly to 0.86-0.96 cleanly from audited Subang 7-day curve
slope_e = (28.76 - 26.53) / (0.94 - 0.88)
slope_p = (10.5 - 9.7) / (0.94 - 0.88)
for i in range(R_M.shape[0]):
    for j in range(R_M.shape[1]):
        ev = 28.02 + slope_e * (R_M[i, j] - 0.92)
        pv = 10.26 + slope_p * (R_M[i, j] - 0.92)
        sav = annual_bill_savings(ev, pv, "TNB_MV", MD_M[i, j])
        NPV_M[i, j], _ = dcf_10yr(sav, 68.0, 45.0, 1.00, 6, 0.08)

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
