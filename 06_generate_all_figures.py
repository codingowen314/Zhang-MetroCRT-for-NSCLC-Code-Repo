"""
generate_final_figures.py
=========================
Generates the publication-grade figures for the MathOnco Final Tables & Figures artifact:
  - Figure 2: Multi-Agent Pharmacokinetic Trajectories
  - Figure 3: Vascular Normalization and Krogh Radial Oxygen Diffusion Shift (2 panels)
  - Figure 4: Hematological Toxicity and Absolute Neutrophil Count Dynamics (Provencio N=65)
  - Figure 5: Macroscopic Tumor Volume Trajectories and RECIST 1.1 Waterfall Plot (2 panels)
  - Figure 6: Kaplan-Meier Progression-Free Survival (PFS) (156-week horizon)

Saves all figures directly into the conversation artifact directory.
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# Import existing model architecture from src.phase4_crt_cisplatin_clinical_model
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.phase4_crt_cisplatin_clinical_model import (
    Phase4CRTCisplatinParams,
    simulate_phase4_crt_cisplatin_trajectory,
    simulate_provencio_virtual_cohort,
    generate_induction_schedule,
    generate_concurrent_crt_schedule,
    generate_provencio_full_schedule,
    compute_radial_oxygen_profile,
    calculate_hypoxic_lq_survival,
)

RESULTS_DIR = os.path.join(REPO_ROOT, "results")
FIGURES_DIR = os.path.join(REPO_ROOT, "figures")
ARTIFACT_DIR = FIGURES_DIR
REV_FIG_DIR = FIGURES_DIR
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

# Set global publication styling
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans', 'Liberation Sans']
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.edgecolor'] = '#333333'
plt.rcParams['axes.linewidth'] = 1.0


def generate_all_final_figures():
    print("[1/6] Simulating single-patient regimens (dt=0.05 h, pk_dt=0.1 h) and N=65 cohort...", flush=True)
    params_default = Phase4CRTCisplatinParams()
    params_single = params_default  # Consistent unified parameters (u1=1.0, alpha_H=0.045, beta_H=0.0017)
    horizon_weeks = 26.0
    horizon_hours = horizon_weeks * 168.0

    vrb_full, cis_full, rt_full = generate_provencio_full_schedule(bsa_m2=1.78)
    vrb_ind, cis_ind, _ = generate_induction_schedule(bsa_m2=1.78)
    vrb_crt, cis_crt, rt_crt = generate_concurrent_crt_schedule(bsa_m2=1.78)

    # 1. Single patient trajectories (fine dt=0.05 h, PK sampled every 0.1 h)
    res_control = simulate_phase4_crt_cisplatin_trajectory(
        params=params_single, vrb_schedule=[], cis_schedule=[], rt_schedule=[], horizon_hours=horizon_hours,
        dt=0.05, pk_sample_dt=0.1, compute_subpopulations=False,
    )
    res_induction = simulate_phase4_crt_cisplatin_trajectory(
        params=params_single, vrb_schedule=vrb_ind, cis_schedule=cis_ind, rt_schedule=[], horizon_hours=horizon_hours,
        dt=0.05, pk_sample_dt=0.1, compute_subpopulations=False,
    )
    res_crt_alone = simulate_phase4_crt_cisplatin_trajectory(
        params=params_single, vrb_schedule=vrb_crt, cis_schedule=cis_crt, rt_schedule=rt_crt, horizon_hours=horizon_hours,
        dt=0.05, pk_sample_dt=0.1, compute_subpopulations=False,
    )
    res_provencio = simulate_phase4_crt_cisplatin_trajectory(
        params=params_single, vrb_schedule=vrb_full, cis_schedule=cis_full, rt_schedule=rt_full, horizon_hours=horizon_hours,
        dt=0.05, pk_sample_dt=0.1, compute_subpopulations=False,
    )

    # 2. Virtual cohort simulation (N=65, continuous multivariate IIV, continuous ODE through Wk 52)
    cohort = simulate_provencio_virtual_cohort(
        n_patients=65,
        seed=42,
        horizon_weeks=156.0,
    )
    print("Simulation completed successfully. Generating figures...", flush=True)

    # =========================================================================
    # FIGURE 2: Multi-Agent Pharmacokinetic Trajectories (Fine-Grid dt=0.1 h)
    # =========================================================================
    print("[2/6] Creating Figure 2: Multi-Agent Pharmacokinetic Trajectories...", flush=True)
    fig2 = plt.figure(figsize=(14, 8.8), dpi=300)
    gs2 = GridSpec(2, 2, height_ratios=[1.35, 1.0], hspace=0.38, wspace=0.30)

    ax2_top = fig2.add_subplot(gs2[0, :])
    pk_t_h = res_provencio.pk_time_hours
    pk_cp = res_provencio.pk_Cp_ng_ml
    pk_cis = res_provencio.pk_C_cis_mg_L
    if pk_t_h is None or pk_cp is None or pk_cis is None:
        raise ValueError("High-resolution PK arrays were not recorded (set pk_sample_dt).")
    pk_t_w = pk_t_h / 168.0
    mask_12w = pk_t_w <= 13.0
    tw_sub = pk_t_w[mask_12w]
    cp_sub = pk_cp[mask_12w]
    ccis_sub = pk_cis[mask_12w]

    c_vrb = "#d35400"
    c_cis = "#6c3483"

    # Shading treatment windows
    ax2_top.axvspan(0.0, 6.0, color="#f39c12", alpha=0.10, label="Induction (Wks 0-6)")
    ax2_top.axvspan(6.0, 12.5, color="#2980b9", alpha=0.10, label="Concurrent CRT (Wks 6-12.5)")

    # Vinorelbine trajectory (left axis — DYNAMIC AUTO-SCALING)
    l1, = ax2_top.plot(tw_sub, cp_sub, color=c_vrb, lw=1.6, antialiased=True,
                       label="Oral Vinorelbine $C_{vrb}(t)$ [ng/mL] (3-Cpt, $\\Delta t=0.1$ h)")
    ax2_top.set_ylabel("Oral Vinorelbine Plasma Conc. (ng/mL)", fontsize=10.5, fontweight="bold", color=c_vrb)
    ax2_top.tick_params(axis="y", labelcolor=c_vrb)
    vrb_ymax = max(1e-3, float(np.max(cp_sub)) * 1.15)
    ax2_top.set_ylim(0.0, vrb_ymax)
    ax2_top.grid(True, ls=":", alpha=0.4)

    # Cisplatin trajectory (right axis — DYNAMIC AUTO-SCALING)
    ax2_r = ax2_top.twinx()
    l2, = ax2_r.plot(tw_sub, ccis_sub, color=c_cis, lw=1.8, ls="-", alpha=0.90, antialiased=True,
                     label="IV Cisplatin $C_{cis}(t)$ [mg/L] (2-Cpt Pulsed Bolus, $\\Delta t=0.1$ h)")
    ax2_r.set_ylabel("IV Cisplatin Plasma Conc. (mg/L)", fontsize=10.5, fontweight="bold", color=c_cis)
    ax2_r.tick_params(axis="y", labelcolor=c_cis)
    cis_ymax = max(1e-3, float(np.max(ccis_sub)) * 1.15)
    ax2_r.set_ylim(0.0, cis_ymax)

    ax2_top.set_title("A. Full 13-Week Multi-Agent Plasma Concentration-Time Trajectories (High-Resolution $\\Delta t=0.1$ h)", fontsize=12, fontweight="bold", pad=10)
    ax2_top.set_xlabel("Time from Treatment Initiation (Weeks)", fontsize=10.5, fontweight="bold")
    ax2_top.set_xlim(0.0, 13.0)
    ax2_top.legend([l1, l2], [str(l1.get_label()), str(l2.get_label())], loc="upper right", fontsize=8.8, framealpha=0.92)

    # Lower Left Panel: 0-24 h IV Cisplatin Bolus Exponential Decay Zoom
    ax2_bl = fig2.add_subplot(gs2[1, 0])
    mask_24h = pk_t_h <= 24.0
    ax2_bl.plot(pk_t_h[mask_24h], pk_cis[mask_24h], color=c_cis, lw=2.5, antialiased=True,
                label="IV Cisplatin Day 1 Bolus ($t_{1/2,\\alpha} \\approx 0.37$ h)")
    ax2_bl.fill_between(pk_t_h[mask_24h], 0.0, pk_cis[mask_24h], color=c_cis, alpha=0.12)
    ax2_bl.set_title("B. 0–24 h IV Cisplatin Bolus Zoom (True Exponential Decay)", fontsize=11, fontweight="bold")
    ax2_bl.set_xlabel("Time Post-Bolus (Hours)", fontsize=10, fontweight="bold")
    ax2_bl.set_ylabel("IV Cisplatin Plasma Conc. (mg/L)", fontsize=10, fontweight="bold", color=c_cis)
    ax2_bl.set_xlim(0.0, 24.0)
    ax2_bl.set_ylim(0.0, cis_ymax)
    ax2_bl.grid(True, ls=":", alpha=0.4)
    ax2_bl.legend(loc="upper right", fontsize=8.5, framealpha=0.92)

    # Lower Right Panel: Induction -> CRT Transition Zoom (Days 35-52.5, fine grid)
    ax2_br = fig2.add_subplot(gs2[1, 1])
    mask_zoom = (pk_t_w >= 5.0) & (pk_t_w <= 7.5)
    tw_days = pk_t_w[mask_zoom] * 7.0
    cp_z = pk_cp[mask_zoom]
    ccis_z = pk_cis[mask_zoom]

    ax2_br.axvspan(35.0, 42.0, color="#f39c12", alpha=0.10)
    ax2_br.axvspan(42.0, 52.5, color="#2980b9", alpha=0.10)
    l_vb, = ax2_br.plot(tw_days, cp_z, color=c_vrb, lw=2.0, antialiased=True, label="Oral VRB (ng/mL)")
    ax2_br.set_ylabel("Oral Vinorelbine (ng/mL)", fontsize=10, fontweight="bold", color=c_vrb)
    ax2_br.tick_params(axis="y", labelcolor=c_vrb)
    ax2_br.set_ylim(0.0, max(1e-3, float(np.max(cp_z)) * 1.15))
    ax2_br.set_xlabel("Time from Treatment Initiation (Days)", fontsize=10, fontweight="bold")
    ax2_br.set_xlim(35.0, 52.5)
    ax2_br.grid(True, ls=":", alpha=0.4)

    ax2_br_r = ax2_br.twinx()
    l_cb, = ax2_br_r.plot(tw_days, ccis_z, color=c_cis, lw=1.9, ls="--", antialiased=True, label="IV Cisplatin #3 (mg/L)")
    ax2_br_r.set_ylabel("IV Cisplatin (mg/L)", fontsize=10, fontweight="bold", color=c_cis)
    ax2_br_r.tick_params(axis="y", labelcolor=c_cis)
    ax2_br_r.set_ylim(0.0, cis_ymax)
    ax2_br.set_title("C. Transition Zoom: Induction $\\to$ CRT (Days 35–52.5)", fontsize=11, fontweight="bold")
    ax2_br.legend([l_vb, l_cb], [str(l_vb.get_label()), str(l_cb.get_label())], loc="upper right", fontsize=8.5, framealpha=0.92)

    fig2_base = os.path.join(ARTIFACT_DIR, "figure2_multi_agent_pk_trajectories")
    fig2.savefig(fig2_base + ".png", dpi=300, bbox_inches="tight")
    fig2.savefig(fig2_base + ".jpg", dpi=300, bbox_inches="tight")
    fig2.savefig(fig2_base + "_EDIT1.png", dpi=300, bbox_inches="tight")
    fig2.savefig(fig2_base + "_EDIT1.jpg", dpi=300, bbox_inches="tight")
    fig2.savefig(os.path.join(REV_FIG_DIR, "figure2_multi_agent_pk_trajectories.png"), dpi=300, bbox_inches="tight")
    plt.close(fig2)
    print("Figure 2 saved successfully.", flush=True)

    # =========================================================================
    # FIGURE 3: Vascular Normalization and Krogh Radial Oxygen Diffusion Shift
    # =========================================================================
    print("[3/6] Creating Figure 3: Vascular Normalization and Krogh Oxygen Profile...", flush=True)
    fig3, axes3 = plt.subplots(1, 2, figsize=(15, 6.5), dpi=300)
    plt.subplots_adjust(wspace=0.28)

    t_w = res_provencio.time_weeks
    phi_thresh = 0.50  # Unified mechanistic threshold aligned with legend & results_summary.json
    mask_rt_sp = (t_w >= 6.0) & (t_w <= 12.5)
    phi_rt_achieved = float(np.mean(res_provencio.Phi_norm[mask_rt_sp]))

    # Panel A: TSP-1 Induction and Normalization Index Plateau
    ax3_a = axes3[0]
    ax3_a.plot(t_w, res_provencio.TSP1, label="Thrombospondin-1 Upregulation $TSP1(t)$", color="#8e44ad", lw=2.4, antialiased=True)
    ax3_a.plot(t_w, res_provencio.Phi_norm, label="Vascular Normalization Index $\\Phi_{norm}(t)$", color="#16a085", lw=2.8, antialiased=True)
    ax3_a.plot(t_w, res_provencio.y_vasc, label="Endothelial Network Support $y_{vasc}(t)$", color="#2980b9", lw=1.8, ls="-", antialiased=True)

    ax3_a.axvspan(0.0, 6.0, color="#f39c12", alpha=0.10, label="Induction Priming Window (Weeks 0-6)")
    ax3_a.axvspan(6.0, 12.5, color="#27ae60", alpha=0.12, label=f"Concurrent RT Window (Mean $\\Phi_{{norm}}={phi_rt_achieved:.2f}$)")

    ax3_a.axhline(phi_thresh, color="#16a085", ls=":", lw=1.8,
                  label=f"Normalization Threshold ($\\Phi_{{norm}} = {phi_thresh:.2f}$)")

    ax3_a.set_title("A. Longitudinal TSP-1 Induction & Normalization Index $\\Phi_{norm}(t)$", fontsize=12, fontweight="bold", pad=10)
    ax3_a.set_xlabel("Time from Treatment Initiation (Weeks)", fontsize=11, fontweight="bold")
    ax3_a.set_ylabel("Normalized Dynamic Index (0.0 to 1.0)", fontsize=11, fontweight="bold")
    ax3_a.set_xlim(0, 26)
    ax3_a.set_ylim(0.0, 1.12)
    ax3_a.grid(True, ls=":", alpha=0.4)
    ax3_a.legend(loc="upper right", fontsize=8.3, framealpha=0.92)

    # Panel B: Krogh Radial Capillary Oxygen Diffusion Profile p(r)
    from scipy.stats import qmc
    ax3_b = axes3[1]

    R_c_fig = params_default.R_c            # 8.0 um (unified across model & figure)
    p_cap0_nom = params_default.p_cap_base  # 40.0 mmHg
    R_t0_nom = params_default.R_t_base      # 120.0 um
    eta_ox = params_default.eta_ox          # 0.50
    eta_vessel = params_default.eta_vessel  # 0.60
    cf_nom = params_default.consumption_factor  # 5.5e-4 mmHg / um^2 (baseline outer rim < 10 mmHg hypoxia)

    def krogh_exact_profile(r_grid, p_cap0, R_t0, cf, phi_norm):
        p_cap = p_cap0 * (1.0 + eta_ox * phi_norm)
        R_t = R_t0 / np.sqrt(1.0 + eta_vessel * phi_norm)
        r_eff = np.clip(r_grid, R_c_fig, R_t)
        drop = cf * (2.0 * (R_t ** 2) * np.log(r_eff / R_c_fig) - (r_eff ** 2 - R_c_fig ** 2))
        return np.maximum(0.0, p_cap - drop)

    def krogh_lhs_ribbon(phi_norm, r_grid, n_lhs=200, seed=42):
        sampler = qmc.LatinHypercube(d=3, seed=seed)
        u = sampler.random(n=n_lhs)
        scales = 0.80 + 0.40 * u
        profiles = np.zeros((n_lhs, len(r_grid)))
        for i in range(n_lhs):
            profiles[i, :] = krogh_exact_profile(
                r_grid,
                p_cap0_nom * scales[i, 0],
                R_t0_nom * scales[i, 1],
                cf_nom * scales[i, 2],
                phi_norm,
            )
        return np.percentile(profiles, 5, axis=0), np.percentile(profiles, 95, axis=0)

    r_phi0 = np.linspace(R_c_fig, R_t0_nom, 250)
    phi_ach = round(phi_rt_achieved, 2)
    R_t_ach = R_t0_nom / np.sqrt(1.0 + eta_vessel * phi_ach)
    R_t_100 = R_t0_nom / np.sqrt(1.0 + eta_vessel * 1.00)
    r_phi_ach = np.linspace(R_c_fig, R_t_ach, 250)
    r_phi100 = np.linspace(R_c_fig, R_t_100, 250)

    p_norm0 = krogh_exact_profile(r_phi0, p_cap0_nom, R_t0_nom, cf_nom, 0.0)
    p_norm_ach = krogh_exact_profile(r_phi_ach, p_cap0_nom, R_t0_nom, cf_nom, phi_ach)
    p_norm100 = krogh_exact_profile(r_phi100, p_cap0_nom, R_t0_nom, cf_nom, 1.0)

    p0_lo, p0_hi = krogh_lhs_ribbon(0.0, r_phi0, n_lhs=200, seed=42)
    pa_lo, pa_hi = krogh_lhs_ribbon(phi_ach, r_phi_ach, n_lhs=200, seed=43)

    ax3_b.fill_between(r_phi0, p0_lo, p0_hi, color="#c0392b", alpha=0.14, label="5th–95th %ile LHS (±20% $p_{cap,0}, R_{t,0}, M_{O2}$)")
    ax3_b.fill_between(r_phi_ach, pa_lo, pa_hi, color="#16a085", alpha=0.16)

    ax3_b.plot(r_phi0, p_norm0, color="#c0392b", lw=2.5, antialiased=True,
               label=rf"Untreated Baseline ($\Phi_{{norm}}=0.0$, $p_{{rim}}={p_norm0[-1]:.1f}$ mmHg)")
    ax3_b.plot(r_phi_ach, p_norm_ach, color="#16a085", lw=2.7, antialiased=True,
               label=rf"Achieved RT Plateau ($\Phi_{{norm}}={phi_ach:.2f}$, $p_{{rim}}={p_norm_ach[-1]:.1f}$ mmHg)")
    ax3_b.plot(r_phi100, p_norm100, color="#27ae60", lw=2.2, ls="--", antialiased=True,
               label=rf"Theoretical Max ($\Phi_{{norm}}=1.0$, $p_{{rim}}={p_norm100[-1]:.1f}$ mmHg)")

    ax3_b.axhspan(0.0, 2.5, color="#7b241c", alpha=0.18, label="Anoxic Zone ($pO_2 < 2.5$ mmHg)")
    ax3_b.axhline(2.5, color="#7b241c", ls=":", lw=1.5)
    ax3_b.axhspan(2.5, 10.0, color="#d35400", alpha=0.07)
    ax3_b.axhline(10.0, color="#d35400", ls="--", lw=1.4, label="Radiobiological Hypoxia ($pO_2 = 10$ mmHg)")
    ax3_b.text(119.0, 11.2, "Hypoxia (10 mmHg)", fontsize=8.0, color="#b34700", ha="right", fontweight="bold")
    ax3_b.text(119.0, 3.6, "Anoxia (2.5 mmHg)", fontsize=8.0, color="#7b241c", ha="right", fontweight="bold")

    ax3_b.set_title("B. Krogh Radial Capillary Oxygen Diffusion Profile $p(r)$", fontsize=12, fontweight="bold", pad=10)
    ax3_b.set_xlabel("Radial Distance from Capillary Center $r$ ($\\mu$m)", fontsize=11, fontweight="bold")
    ax3_b.set_ylabel("Interstitial Oxygen Tension $pO_2(r)$ (mmHg)", fontsize=11, fontweight="bold")
    ax3_b.set_xlim(R_c_fig, 122.0)
    ax3_b.set_ylim(0.0, 74.0)
    ax3_b.grid(True, ls=":", alpha=0.4)
    ax3_b.legend(loc="upper right", fontsize=7.6, framealpha=0.92)

    fig3_base = os.path.join(ARTIFACT_DIR, "figure3_vascular_normalization_krogh_oxygen")
    fig3.savefig(fig3_base + ".png", dpi=300, bbox_inches="tight")
    fig3.savefig(fig3_base + ".jpg", dpi=300, bbox_inches="tight")
    fig3.savefig(fig3_base + "_EDIT1.2.png", dpi=300, bbox_inches="tight")
    fig3.savefig(fig3_base + "_EDIT1.2.jpg", dpi=300, bbox_inches="tight")
    fig3.savefig(os.path.join(REV_FIG_DIR, "figure3_vascular_normalization_krogh_oxygen.png"), dpi=300, bbox_inches="tight")
    plt.close(fig3)
    print("Figure 3 saved to EDIT1.2 and revision_figures targets successfully.", flush=True)

    # =========================================================================
    # FIGURE 4: Hematological Toxicity and Absolute Neutrophil Count Dynamics
    # =========================================================================
    print("[4/5] Creating Figure 4: Hematological Toxicity Dynamics (Provencio N=65)...", flush=True)
    fig4, ax4 = plt.subplots(figsize=(14, 7.5), dpi=300)

    t_w_cohort = cohort.time_weeks
    # Truncate x-axis at Week 16 to increase data density across active treatment and recovery
    mask_16 = t_w_cohort <= 16.0
    tw_sub_c = t_w_cohort[mask_16]
    circ_sub = cohort.all_CIRC[mask_16, :]

    # Shaded clinical treatment phases
    ax4.axvspan(0.0, 6.0, color="#f39c12", alpha=0.08, label="Induction Phase (Weeks 0-6): VRB 50mg M/W/F + Cisplatin 80mg/m²")
    ax4.axvspan(6.0, 12.5, color="#2980b9", alpha=0.08, label="Concurrent CRT Phase (Weeks 6-12.5): VRB 30mg M/W/F + Cisplatin + RT")

    # Plot individual virtual patient trajectories
    for i in range(cohort.n_patients):
        ax4.plot(tw_sub_c, circ_sub[:, i], color="#34495e", alpha=0.18, lw=0.9, antialiased=True)

    # Median and Percentile bands
    med_circ = np.median(circ_sub, axis=1)
    p25_circ = np.percentile(circ_sub, 25, axis=1)
    p75_circ = np.percentile(circ_sub, 75, axis=1)
    p05_circ = np.percentile(circ_sub, 5, axis=1)
    p95_circ = np.percentile(circ_sub, 95, axis=1)

    ax4.fill_between(tw_sub_c, p05_circ, p95_circ, color="#3498db", alpha=0.15, antialiased=True, label="Cohort 90% Prediction Interval (5th-95th %ile)")
    ax4.fill_between(tw_sub_c, p25_circ, p75_circ, color="#2980b9", alpha=0.25, antialiased=True, label="Interquartile Range (IQR, 25th-75th %ile)")
    ax4.plot(tw_sub_c, med_circ, color="#1b4f72", lw=3.2, antialiased=True, label=f"Cohort Median ANC Trajectory ($N={cohort.n_patients}$)")

    # CTCAE v5.0 Toxicity Reference Thresholds
    ax4.axhline(5.05, color="#27ae60", ls=":", lw=1.5, label="Baseline Reserve ($Circ_0 = 5.05 \\times 10^9$/L)")
    ax4.axhline(1.5, color="#f39c12", ls="--", lw=1.8, label="CTCAE Grade 2 Neutropenia Threshold (1.5 x 10⁹/L)")
    ax4.axhline(1.0, color="#e74c3c", ls="--", lw=2.2, label="CTCAE Grade 3 Neutropenia Threshold (1.0 x 10⁹/L)")
    ax4.axhline(0.5, color="#922b21", ls=":", lw=2.0, label="CTCAE Grade 4 Life-Threatening (0.5 x 10⁹/L)")

    ax4.set_title("Longitudinal Absolute Neutrophil Count $\\text{CIRC}(t)$ Dynamics in Provencio Virtual Cohort ($N=65$)",
                  fontsize=13, fontweight="bold", pad=12)
    ax4.set_xlabel("Time from Treatment Initiation (Weeks)", fontsize=11, fontweight="bold")
    ax4.set_ylabel("Absolute Neutrophil Count ($10^9$ cells/L)", fontsize=11, fontweight="bold")
    ax4.set_xlim(0.0, 16.0)
    ax4.set_ylim(0.0, 8.5)
    ax4.grid(True, ls=":", alpha=0.4)
    ax4.legend(loc="upper right", fontsize=8.8, framealpha=0.94)

    fig4_base = os.path.join(ARTIFACT_DIR, "figure4_hematological_toxicity_anc_dynamics")
    fig4.savefig(fig4_base + ".png", dpi=300, bbox_inches="tight")
    fig4.savefig(fig4_base + ".jpg", dpi=300, bbox_inches="tight")
    fig4.savefig(fig4_base + "_EDIT1.png", dpi=300, bbox_inches="tight")
    fig4.savefig(fig4_base + "_EDIT1.jpg", dpi=300, bbox_inches="tight")
    plt.close(fig4)
    print("Figure 4 saved to EDIT1 targets successfully.", flush=True)

    # =========================================================================
    # FIGURE 5: Macroscopic Tumor Volume Trajectories & RECIST 1.1 Waterfall Plot
    # =========================================================================
    print("[5/5] Creating Figure 5: Tumor Volume Trajectories & RECIST 1.1 Waterfall...", flush=True)
    fig5, axes5 = plt.subplots(1, 2, figsize=(16, 7), dpi=300)
    plt.subplots_adjust(wspace=0.28)

    # Panel A: Macroscopic Tumor Volume Trajectories V(t)
    ax5_a = axes5[0]
    c_ctrl = "#2c3e50"
    c_ind  = "#e67e22"
    c_crt  = "#2980b9"
    c_prov = "#27ae60"

    t_w_sing = res_provencio.time_weeks
    ax5_a.plot(t_w_sing, res_control.tumor_volume_V, label="Untreated Control (Logistic Growth)", color=c_ctrl, lw=2.5, ls="--", zorder=3, antialiased=True)
    ax5_a.plot(t_w_sing, res_induction.tumor_volume_V, label="Induction Chemo Alone (VRB+Cis, No RT)", color=c_ind, lw=2.5, ls="-.", zorder=4, antialiased=True)
    ax5_a.plot(t_w_sing, res_provencio.tumor_volume_V, label="Provencio 2-Phase Protocol (Ind Wks 0–6 $\\to$ CRT Wks 6–12.5)", color=c_prov, lw=3.0, ls="-", zorder=5, antialiased=True)
    ax5_a.plot(t_w_sing, res_crt_alone.tumor_volume_V, label="Concurrent CRT Alone (No Induction, RT Wks 6–12.5)", color=c_crt, lw=2.6, ls="--", zorder=7, antialiased=True)

    ax5_a.axvspan(0.0, 6.0, color="#f39c12", alpha=0.10, label="Induction Window (Weeks 0-6)")
    ax5_a.axvspan(6.0, 12.5, color="#2980b9", alpha=0.12, label="Concurrent CRT Window (Weeks 6-12.5, 66 Gy)")

    # Zoomed inset (Weeks 5.5–12.5) to clearly distinguish Concurrent CRT Alone vs. Provencio 2-Phase
    ax5_ins = ax5_a.inset_axes([0.46, 0.28, 0.44, 0.36])
    m_ins = (t_w_sing >= 5.5) & (t_w_sing <= 12.5)
    ax5_ins.plot(t_w_sing[m_ins], res_provencio.tumor_volume_V[m_ins], color=c_prov, lw=2.5, ls="-", zorder=5)
    ax5_ins.plot(t_w_sing[m_ins], res_crt_alone.tumor_volume_V[m_ins], color=c_crt, lw=2.2, ls="--", zorder=7)
    ax5_ins.set_xlim(5.5, 12.5)
    ax5_ins.set_ylim(0.0, max(float(np.max(res_provencio.tumor_volume_V[m_ins])), float(np.max(res_crt_alone.tumor_volume_V[m_ins]))) * 1.10)
    ax5_ins.set_title("RT Window Zoom (Wks 5.5–12.5)", fontsize=8.0, fontweight="bold", pad=4,
                      bbox=dict(facecolor="white", edgecolor="none", alpha=0.92, pad=1.5))
    ax5_ins.tick_params(labelsize=7.2)
    ax5_ins.grid(True, ls=":", alpha=0.4)

    ax5_a.set_title("A. Comparative Macroscopic Tumor Volume Trajectories $V(t)$", fontsize=12, fontweight="bold", pad=10)
    ax5_a.set_xlabel("Time from Treatment Initiation (Weeks)", fontsize=11, fontweight="bold")
    ax5_a.set_ylabel("Tumor Volume $V(t)$ ($mm^3$)", fontsize=11, fontweight="bold")
    ax5_a.set_xlim(0, 26)
    ax5_a.set_ylim(0, max(res_control.tumor_volume_V) * 1.05)
    ax5_a.grid(True, ls=":", alpha=0.4)
    ax5_a.legend(loc="upper left", fontsize=8.2, framealpha=0.92)

    # Panel B: Operational RECIST Waterfall Plot (N=65) — synced with evaluate_endpoints (CR: chg <= -95.0%)
    ax5_b = axes5[1]
    sorted_indices = np.argsort(cohort.patient_best_diam_changes)[::-1]
    sorted_changes = cohort.patient_best_diam_changes[sorted_indices]

    bar_colors = []
    strict_cr = 0
    strict_pr = 0
    strict_sd = 0
    strict_pd = 0

    for chg in sorted_changes:
        if chg <= -95.0:
            # Operational Complete Response (CR): best diameter change <= -95.0% (d_min / d_0 <= 0.05)
            bar_colors.append("#1b7837")
            strict_cr += 1
        elif chg <= -30.0:
            # Partial Response (PR): -30.0% to > -95.0%
            bar_colors.append("#2ecc71")
            strict_pr += 1
        elif chg >= 20.0:
            # Progressive Disease (PD): >= +20.0%
            bar_colors.append("#e74c3c")
            strict_pd += 1
        else:
            # Stable Disease (SD): -29.9% to +19.9%
            bar_colors.append("#f39c12")
            strict_sd += 1

    ax5_b.bar(range(len(sorted_changes)), sorted_changes, color=bar_colors, width=0.85, alpha=0.90)
    ax5_b.axhline(0.0, color="#2c3e50", lw=1.0)
    ax5_b.axhline(-30.0, color="#27ae60", ls="--", lw=1.6, label="RECIST 1.1 Partial Response Cutoff (-30%)")
    ax5_b.axhline(20.0, color="#e74c3c", ls="--", lw=1.6, label="RECIST 1.1 Disease Progression Cutoff (+20%)")

    # Legend patches strictly matching evaluate_endpoints & results_summary.json
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#1b7837", label=f"Operational Complete Response (CR, ≤ −95.0%): {strict_cr} ({strict_cr/cohort.n_patients*100:.1f}%)"),
        Patch(facecolor="#2ecc71", label=f"Partial Response (PR, −30.0% to > −95.0%): {strict_pr} ({strict_pr/cohort.n_patients*100:.1f}%)"),
        Patch(facecolor="#f39c12", label=f"Stable Disease (SD, −29.9% to +19.9%): {strict_sd} ({strict_sd/cohort.n_patients*100:.1f}%)"),
        Patch(facecolor="#e74c3c", label=f"Progressive Disease (PD, ≥ +20.0%): {strict_pd} ({strict_pd/cohort.n_patients*100:.1f}%)"),
    ]

    ax5_b.set_title(f"B. Operational RECIST Best Target Lesion Waterfall Plot ($N={cohort.n_patients}$)", fontsize=12, fontweight="bold", pad=10)
    ax5_b.set_xlabel("Virtual Patient Rank", fontsize=11, fontweight="bold")
    ax5_b.set_ylabel("Best Percentage Change in Target Lesion Diameter (%)", fontsize=11, fontweight="bold")
    ax5_b.set_xlim(-1, cohort.n_patients)
    ax5_b.set_ylim(-105, 45)
    ax5_b.grid(True, ls=":", alpha=0.4)
    ax5_b.legend(handles=legend_elements, loc="lower left", fontsize=8.0, framealpha=0.92)

    fig5_base = os.path.join(ARTIFACT_DIR, "figure5_tumor_volume_recist_waterfall")
    fig5.savefig(fig5_base + ".png", dpi=300, bbox_inches="tight")
    fig5.savefig(fig5_base + ".jpg", dpi=300, bbox_inches="tight")
    fig5.savefig(fig5_base + "_EDIT1.png", dpi=300, bbox_inches="tight")
    fig5.savefig(fig5_base + "_EDIT1.jpg", dpi=300, bbox_inches="tight")
    plt.close(fig5)
    print("Figure 5 saved to EDIT1 targets successfully.", flush=True)

    # =========================================================================
    # FIGURE 6: Kaplan-Meier Progression-Free Survival (PFS) — q8w RECIST vs Continuous + 200-Trial VPC
    # =========================================================================
    print("[6/6] Creating Figure 6: Kaplan-Meier PFS (24-month censored, q8w + Continuous + VPC)...", flush=True)
    fig6, ax6 = plt.subplots(figsize=(13, 7.5), dpi=300)

    rev_npz = os.path.join(RESULTS_DIR, "revision_plot_data.npz")
    rev_data = np.load(rev_npz)
    t_grid_m = rev_data["t_grid_24m"]
    km_q8w = rev_data["ep_q8w_krogh_km"] * 100.0
    km_cont = rev_data["ep_cont_krogh_km"] * 100.0
    vpc_p05 = rev_data["vpc_km_q8w_p05"] * 100.0
    vpc_p95 = rev_data["vpc_km_q8w_p95"] * 100.0
    ep_q8w_pfs = rev_data["ep_q8w_pfs_m"]

    # 90% VPC Prediction Band (200 replicated trials x 65 patients)
    ax6.fill_between(t_grid_m, vpc_p05, vpc_p95, step="post", color="#2ecc71", alpha=0.18, antialiased=True,
                     label="90% VPC Prediction Band (200 Trials × $N=65$, q8w RECIST 1.1)")

    # Load dynamic summary metrics (single source of truth)
    import json
    with open(os.path.join(RESULTS_DIR, "results_summary.json")) as f:
        rs = json.load(f)
    q8w_ep = rs["cohort_n65_q8w_recist"]
    cont_ep = rs["cohort_n65_continuous_vol"]

    # Overlay discrete q8w RECIST 1.1 & continuous volumetric KM curves
    ax6.step(t_grid_m, km_q8w, where="post", color="#1e8449", lw=2.8, antialiased=True,
             label=f"Discrete q8w RECIST 1.1 KM (Median: {q8w_ep['mPFS']:.1f} m, 12m PFS: {q8w_ep['PFS12']:.1f}%)")
    ax6.step(t_grid_m, km_cont, where="post", color="#5dade2", lw=2.4, ls="-", antialiased=True,
             label=f"Continuous Volumetric KM (Median: {cont_ep['mPFS']:.1f} m, 12m PFS: {cont_ep['PFS12']:.1f}%)")

    # Clinical benchmark overlay (Provencio median PFS 11.8 m [8.3-15.3], 12m PFS 49.0%)
    ax6.axvspan(8.3, 15.3, color="#f39c12", alpha=0.12, label="Provencio Benchmark 95% CI [8.3–15.3 months]")
    ax6.axvline(11.8, color="#d35400", ls="--", lw=1.8, label="Provencio Benchmark Median PFS (11.8 months)")
    ax6.scatter([12.0], [49.0], color="#c0392b", s=110, zorder=8, marker="D", edgecolor="white", linewidth=1.2,
                label="Provencio Benchmark 12-month PFS (49.0%)")
    ax6.axhline(50.0, color="#555555", ls=":", lw=1.2, label="50% Median Survival Reference")

    ax6.set_title("Kaplan-Meier Progression-Free Survival (PFS): Exact Krogh q8w RECIST 1.1 vs. Continuous & 200-Trial VPC",
                  fontsize=12.5, fontweight="bold", pad=12)
    ax6.set_xlabel("Time from Treatment Initiation (Months) [Censored at 24 Months]", fontsize=11, fontweight="bold")
    ax6.set_ylabel("Progression-Free Survival Probability (%)", fontsize=11, fontweight="bold")
    ax6.set_xlim(0.0, 24.0)
    ax6.set_xticks(np.arange(0, 25, 4))
    ax6.set_ylim(-2.0, 105.0)
    ax6.grid(True, ls=":", alpha=0.4)
    ax6.legend(loc="upper right", fontsize=8.4, framealpha=0.94)

    risk_times = [0, 4, 8, 12, 16, 20, 24]
    risk_counts = [int(np.sum(ep_q8w_pfs >= t)) for t in risk_times]
    risk_text = "Patients at Risk (q8w):  " + "      ".join([f"{t}m: {n}" for t, n in zip(risk_times, risk_counts)])
    ax6.text(0.5, -0.12, risk_text, transform=ax6.transAxes, ha="center", fontsize=9.5, fontweight="bold", color="#333333")

    fig6_base = os.path.join(ARTIFACT_DIR, "figure6_kaplan_meier_pfs")
    fig6.savefig(fig6_base + ".png", dpi=300, bbox_inches="tight")
    fig6.savefig(fig6_base + ".jpg", dpi=300, bbox_inches="tight")
    fig6.savefig(fig6_base + "_EDIT1.png", dpi=300, bbox_inches="tight")
    fig6.savefig(fig6_base + "_EDIT1.jpg", dpi=300, bbox_inches="tight")
    fig6.savefig(os.path.join(REV_FIG_DIR, "figure6_kaplan_meier_pfs.png"), dpi=300, bbox_inches="tight")
    plt.close(fig6)
    print("Figure 6 saved to EDIT1 and revision_figures targets successfully.", flush=True)

    # Also copy updated Figure 2 and Figure 5 to revision_figures/
    import shutil
    for fname in [
        "figure2_multi_agent_pk_trajectories.png",
        "figure4_hematological_toxicity_anc_dynamics.png",
        "figure5_tumor_volume_recist_waterfall.png",
    ]:
        src = os.path.join(ARTIFACT_DIR, fname)
        dst = os.path.join(REV_FIG_DIR, fname)
        if os.path.exists(src) and os.path.abspath(src) != os.path.abspath(dst):
            shutil.copy2(src, dst)

    # =========================================================================
    # FIGURE 7 / SUPPLEMENTARY FIGURE S1: Myelosuppression OAT Tornado & LHS Sensitivity
    # =========================================================================
    print("[7/7] Creating Figure 7 / Supplementary S1: Myelosuppression OAT Tornado & PRCC/SRCC...", flush=True)
    rev_json = os.path.join(RESULTS_DIR, "revision_results.json")
    with open(rev_json) as f:
        rj = json.load(f)
    sens = rj["task6b_myelosuppression_sensitivity"]
    p_names = sens["params"]
    pretty = {
        "IC50_cis": r"$IC_{50,\mathrm{cis}}$",
        "IC50_vrb_tox": r"$IC_{50,\mathrm{vrb,tox}}$",
        "gamma_fb": r"$\gamma_{\mathrm{fb}}$",
        "k_tr": r"$k_{\mathrm{tr}}$",
        "ANC_0": r"$\mathrm{ANC}_0$",
    }
    base_ind = sens["baseline"]["G34_ind"]
    base_crt = sens["baseline"]["G34_crt"]
    base_nad = sens["baseline"]["median_nadir_all"]

    # Sort by continuous median ANC nadir OAT swing (eliminates identical discrete-count ties)
    swings = []
    for pn in p_names:
        o = sens["oat"][pn]
        s_nad = abs(o["plus25"]["pct_change_median_nadir"] - o["minus25"]["pct_change_median_nadir"])
        swings.append(s_nad)
    order = np.argsort(swings)
    p_ord = [p_names[i] for i in order]

    figS1, (axS1_l, axS1_r) = plt.subplots(1, 2, figsize=(15.5, 6.4), dpi=300)
    plt.subplots_adjust(wspace=0.32)

    y_pos = np.arange(len(p_ord))
    bar_h = 0.34

    # Left: OAT Tornado Plot on continuous % change in median ANC nadir
    for idx, pn in enumerate(p_ord):
        o = sens["oat"][pn]
        lo_p = o["minus25"]["pct_change_median_nadir"]
        hi_p = o["plus25"]["pct_change_median_nadir"]
        axS1_l.barh(idx + bar_h/2, lo_p, height=bar_h, color="#c0392b", alpha=0.88,
                    label="−25% parameter perturbation" if idx == 0 else None)
        axS1_l.barh(idx - bar_h/2, hi_p, height=bar_h, color="#2980b9", alpha=0.88,
                    label="+25% parameter perturbation" if idx == 0 else None)
        # Annotate exact % values (shows non-zero IC50_cis clearly!)
        axS1_l.text(lo_p + (0.6 if lo_p >= 0 else -0.6), idx + bar_h/2, f"{lo_p:+.2f}%",
                    va="center", ha="left" if lo_p >= 0 else "right", fontsize=7.6, color="#922b21")
        axS1_l.text(hi_p + (0.6 if hi_p >= 0 else -0.6), idx - bar_h/2, f"{hi_p:+.2f}%",
                    va="center", ha="left" if hi_p >= 0 else "right", fontsize=7.6, color="#1f618d")

    axS1_l.axvline(0.0, color="#222222", lw=1.2)
    axS1_l.set_yticks(y_pos)
    axS1_l.set_yticklabels([pretty[pn] for pn in p_ord], fontsize=11)
    axS1_l.set_xlabel(r"% Change in Cohort Median ANC Nadir ($\Delta\%$ vs. Baseline)", fontsize=10.5, fontweight="bold")
    axS1_l.set_title(f"A. Local OAT (±25%) Tornado Plot\n(Baseline Median Nadir: {base_nad:.2f}×10⁹/L | Ind G3/4: {base_ind:.1f}%)", fontsize=11.3, fontweight="bold")
    axS1_l.grid(True, axis="x", ls=":", alpha=0.45)
    axS1_l.legend(loc="lower right", fontsize=8.5, framealpha=0.92)

    # Right: 500-sample LHS — Semi-partial Rank Correlation (SRCC, sum r^2 <= 1.0) & PRCC
    srcc_d = sens["srcc_semi_partial_overall_nadir"]
    prcc_d = sens["prcc_overall_nadir"]
    sr_order = np.argsort([abs(srcc_d[pn]["r"]) for pn in p_names])
    pp_ord = [p_names[i] for i in sr_order]
    y_p2 = np.arange(len(pp_ord))
    w_b = 0.34
    r_sr = [srcc_d[pn]["r"] for pn in pp_ord]
    r_pr = [prcc_d[pn]["r"] for pn in pp_ord]

    axS1_r.barh(y_p2 + w_b/2, r_sr, height=w_b, color="#16a085", alpha=0.90,
                label=rf"Semi-partial SRCC ($\sum sr_i^2={sens['sum_srcc_sq_overall']:.3f} \leq 1.0$)")
    axS1_r.barh(y_p2 - w_b/2, r_pr, height=w_b, color="#2c3e50", alpha=0.75,
                label=rf"Partial PRCC ($R^2={sens['rank_r2_overall']:.3f}$, $\sum r_i^2={sens['sum_prcc_sq_overall']:.2f}$)")

    for i, (vs, vp) in enumerate(zip(r_sr, r_pr)):
        axS1_r.text(vs + (0.02 if vs >= 0 else -0.02), i + w_b/2, f"{vs:+.2f}",
                    va="center", ha="left" if vs >= 0 else "right", fontsize=7.6, fontweight="bold", color="#0e6251")
        axS1_r.text(vp + (0.02 if vp >= 0 else -0.02), i - w_b/2, f"{vp:+.2f}",
                    va="center", ha="left" if vp >= 0 else "right", fontsize=7.4, color="#2c3e50")

    axS1_r.axvline(0.0, color="#222222", lw=1.2)
    axS1_r.set_yticks(y_p2)
    axS1_r.set_yticklabels([pretty[pn] for pn in pp_ord], fontsize=11)
    axS1_r.set_xlim(-0.45, 1.18)
    axS1_r.set_xlabel("Rank Correlation Coefficient (SRCC / PRCC)", fontsize=10.5, fontweight="bold")
    axS1_r.set_title(f"B. Global LHS Sensitivity (N={sens['n_lhs']} Samples, ±25%)\nMedian Patient ANC Nadir: SRCC vs. PRCC", fontsize=11.3, fontweight="bold")
    axS1_r.grid(True, axis="x", ls=":", alpha=0.45)
    axS1_r.legend(loc="lower right", fontsize=8.1, framealpha=0.92)

    s1_art = os.path.join(ARTIFACT_DIR, "supplementary_figure_S1_myelosuppression_sensitivity.png")
    s1_rev = os.path.join(REV_FIG_DIR, "supplementary_figure_S1_myelosuppression_sensitivity.png")
    f7_rev = os.path.join(REV_FIG_DIR, "figure7_myelosuppression_sensitivity.png")
    figS1.savefig(s1_art, dpi=300, bbox_inches="tight")
    figS1.savefig(s1_rev, dpi=300, bbox_inches="tight")
    figS1.savefig(f7_rev, dpi=300, bbox_inches="tight")
    plt.close(figS1)
    print("Figure 7 / Supplementary Figure S1 saved successfully.", flush=True)

    print("\nAll updated publication figures and Supplementary Figure S1 generated successfully!", flush=True)


if __name__ == "__main__":
    generate_all_final_figures()
