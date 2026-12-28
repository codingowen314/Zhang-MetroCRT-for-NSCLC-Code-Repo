"""
pd_efficacy_submodel_actual.py
==============================
Pharmacodynamic (PD) Efficacy Sub-Model for Tumor Growth, Differential
Chemosensitivity, Antiangiogenic Dynamics, and Resistance Emergence.

Biological & Pharmacodynamic Foundations:
------------------------------------------
The submodel implements the semi-mechanistic tumor-angiogenesis differential
equations formulated by Ciccolini et al. (2017) and validated against clinical
metronomic oral vinorelbine trials (Barlesi et al., 2010; TEMPO LUNG):

  1. Hypothesis 1 (Gompertzian Proliferation & Carrying Capacity):
     Solid tumor growth follows Gompertzian kinetics, where the net growth rate
     spontaneously decelerates as tumor volume (y4) approaches an asymptotic
     carrying capacity (K = 2000 mm^3).
     
  2. Hypothesis 2 (Differential Chemosensitivity & Cellular Damage):
     Genetically stable host endothelial cells forming tumor vasculature are
     highly vulnerable to low-dose metronomic chemotherapy, exhibiting lower
     repair kinetics (a2 = 0.155) compared to rapidly repairing cancer cells
     (a1 = 447.0, b1 = -2.24).

  3. Hypothesis 3 (Angiogenesis-Dependent Growth Restriction):
     The tumor's effective carrying capacity is dynamically constrained by its
     supporting vascular network (y5). Endothelial destruction (N2 = u2*y3)
     suppresses vascular support, directly reducing tumor expansion.

  4. Hypothesis 4 (Differential Resistance Emergence):
     Unlike genetically stable endothelial cells, malignant tumor cells acquire
     chemoresistance over time. Resistance emergence (y6) exponentially dampens
     cytotoxic tumor kill efficiency via factor exp(-res * y6).

Governing Differential Equations (y1 through y6):
-------------------------------------------------
  1. Pharmacokinetic Driver (y1):
     dy1/dt = -(Cl / V) * y1 + u(t) / V
     where Cl is systemic clearance (41.9 L/h), V is distribution volume (22.2 L),
     and u(t) is the drug input flux (mg/h).

  2. Cytotoxic Damage on Tumor Cells (y2):
     dy2/dt = -a1 * exp(-b1 * y2) * y2 + (y1 - c1) * H(y1 - c1)
     where a1 = 447, b1 = -2.24, c1 = 0, and H(.) is the Heaviside step function.

  3. Antiangiogenic Damage on Endothelial Cells (y3):
     dy3/dt = -a2 * exp(-b2 * y3) * y3 + (y1 - c2) * H(y1 - c2)
     where a2 = 0.155, b2 = 0, and c2 = 0.

  4. Macroscopic Tumor Burden Dynamics (y4):
     dy4/dt = lambda * y5 * log(K / y4) * y4 - N1 * y4
     where lambda = 0.00262 (1/h), K = 2000 mm^3, and N1 = exp(-res * y6) * u1 * y2.

  5. Vascular Network Dynamics (y5):
     dy5/dt = R - (R + N2) * y5
     where R = 1.0 (1/h) is the vascular renewal rate, and N2 = u2 * y3.

  6. Emergence of Chemoresistance (y6):
     dy6/dt = (y1 - c1) * H(y1 - c1)
     with res = 0.0213, u1 = 1.0, u2 = 1.0.

Observation / Transit Delay:
----------------------------
  Macroscopic radiographic tumor detection incorporates a physiological delay:
    V_delayed(t) = y4(max(0, t - tau)), with tau = 168 hours (7 days).

References:
  - Ciccolini J, Barbolosi D, Meille C, Pasquier E, André N, et al.
    Pharmacokinetics and Pharmacodynamics-Based Mathematical Modeling Identifies
    an Optimal Protocol for Metronomic Chemotherapy. Cancer Res. 2017;77(17):4723-4733.
  - Barlesi F, et al. Phase Ia/Ib trial of metronomic oral vinorelbine in non-small
    cell lung cancer and malignant pleural mesothelioma (TEMPO LUNG).
    Cancer Chemother Pharmacol. 2010.
"""

from dataclasses import dataclass, asdict
from typing import Callable, Optional, Tuple, Dict, Any, Union
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =============================================================================
# 1. PARAMETERS & CONFIGURATION
# =============================================================================
@dataclass(frozen=True)
class PDEfficacyParams:
    """
    Structured configuration block holding all biological, pharmacokinetic,
    and pharmacodynamic constants for the Ciccolini PD Efficacy Sub-Model.
    """

    # Pharmacokinetic Parameters (Oral Vinorelbine Disposition)
    Cl: float = 41.9            # Systemic clearance (L/h)
    V: float = 22.2             # Central volume of distribution (L)
    F: float = 0.360            # Absolute oral bioavailability fraction (36%)
    ka: float = 0.481           # First-order oral absorption rate constant (1/h)
    u_infusion: float = 0.0     # Baseline continuous infusion rate (mg/h)
    u_func: Optional[Callable[[float], float]] = None  # User-specified input flux function u(t)

    # Threshold Concentrations for Activation (c1, c2)
    c1: float = 0.0             # Activation threshold for tumor cytotoxicity (mg/L, fixed c1 = 0)
    c2: float = 0.0             # Activation threshold for endothelial damage (mg/L, fixed c2 = 0)

    # Chemosensitivity & Cellular Repair Parameters (a1, b1, a2, b2)
    a1: float = 447.0           # Cytotoxic repair rate / sensitivity constant on cancer cells (mean = 447)
    b1: float = -2.24           # Non-linear saturation parameter for cancer repair (mean = -2.24)
    a2: float = 0.155           # Endothelial cell damage / repair rate constant (mean = 0.155)
    b2: float = 0.0             # Non-linear saturation parameter for endothelial cells (fixed b2 = 0)

    # Tumor Growth & Vascular Support Constants
    lambda_growth: float = 0.00262  # Innate Gompertzian growth constant multiplier (mean = 0.00262 1/h)
    K: float = 2000.0               # Gompertzian carrying capacity (mathematically fixed at 2,000 mm^3)
    R: float = 1.0                  # Baseline endothelial renewal and vascular recovery rate (fixed R = 1.0 1/h)

    # Resistance & Efficacy Scaling Parameters
    res: float = 0.0213         # Resistance emergence constant dampening tumor cell kill (fixed res = 0.0213)
    u1: float = 1.0             # Efficacy scaling factor converting cytotoxic damage y2 to kill rate N1
    u2: float = 1.0             # Efficacy scaling factor converting antiangiogenic damage y3 to kill rate N2

    # Baseline State & Imaging Observation Delay
    y4_0: float = 27.1          # Baseline initial tumor burden condition (mean = 27.1 mm^3)
    tau: float = 168.0          # Transit delay for macroscopic tumor visualization (168 hours / 7 days)

    def get_u(self, t: float) -> float:
        """
        Computes the instantaneous drug input flux u(t) in mg/h.
        If a custom dosing function is provided, evaluates u_func(t).
        Otherwise returns baseline infusion rate u_infusion.
        """
        if self.u_func is not None:
            return max(0.0, float(self.u_func(t)))
        return max(0.0, float(self.u_infusion))

    def to_dict(self) -> Dict[str, Any]:
        """Exports configuration constants as a structured Python dictionary."""
        return asdict(self)


# =============================================================================
# 2. VECTOR ODE SYSTEM FUNCTION
# =============================================================================
def system(
    t: float,
    y: np.ndarray,
    params: Union[PDEfficacyParams, Dict[str, Any]],
) -> np.ndarray:
    """
    Vector-based ODE system for the Ciccolini Tumor-Angiogenesis PD Efficacy Sub-Model.

    SciPy-compliant signature: system(t, y, params) -> dy/dt

    State Vector Compartments:
        y[0] -> y1 : Pharmacokinetic driver / central plasma drug concentration (mg/L)
        y[1] -> y2 : Cytotoxic damage / effect on cancer cells (arbitrary units)
        y[2] -> y3 : Antiangiogenic damage / effect on endothelial cells (arbitrary units)
        y[3] -> y4 : Macroscopic tumor burden dynamics (tumor volume, mm^3)
        y[4] -> y5 : Vascular network dynamics / endothelial support capacity (normalized, 0 to 1)
        y[5] -> y6 : Cumulative emergence of chemoresistance index

    Mathematical Bounds & Physiological Constraints:
        - y1 >= 0.0     : Drug plasma concentration cannot be negative.
        - y2 >= 0.0     : Cytotoxic damage accumulation is non-negative.
        - y3 >= 0.0     : Antiangiogenic damage accumulation is non-negative.
        - 1e-12 <= y4 <= K : Tumor burden is bounded strictly above zero (to prevent log singularities)
                           and dynamically constrained by carrying capacity K = 2,000 mm^3.
        - 0.0 <= y5 <= 1.0 : Vascular support is normalized between 0 (complete shutdown) and 1 (fully intact).
        - y6 >= 0.0     : Chemoresistance index increases monotonically from 0.0.

    Parameters:
        t (float): Current simulation time in hours.
        y (np.ndarray): State vector [y1, y2, y3, y4, y5, y6].
        params (PDEfficacyParams or dict): Model parameter object or parameter dictionary.

    Returns:
        np.ndarray: Derivatives vector [dy1/dt, dy2/dt, dy3/dt, dy4/dt, dy5/dt, dy6/dt].
    """
    # Unpack state vector variables
    y1_pk, y2_cyto, y3_angio, y4_tumor, y5_vasc, y6_resist = y

    # Extract parameter values from dataclass or dictionary
    if isinstance(params, dict):
        Cl = float(params.get("Cl", 41.9))
        V = float(params.get("V", 22.2))
        c1 = float(params.get("c1", 0.0))
        c2 = float(params.get("c2", 0.0))
        a1 = float(params.get("a1", 447.0))
        b1 = float(params.get("b1", -2.24))
        a2 = float(params.get("a2", 0.155))
        b2 = float(params.get("b2", 0.0))
        lambda_growth = float(params.get("lambda_growth", params.get("lambda", 0.00262)))
        K = float(params.get("K", 2000.0))
        R = float(params.get("R", 1.0))
        res = float(params.get("res", 0.0213))
        u1 = float(params.get("u1", 1.0))
        u2 = float(params.get("u2", 1.0))
        u_func = params.get("u_func", None)
        u_t = float(u_func(t)) if callable(u_func) else float(params.get("u_infusion", 0.0))
    else:
        Cl = params.Cl
        V = params.V
        c1 = params.c1
        c2 = params.c2
        a1 = params.a1
        b1 = params.b1
        a2 = params.a2
        b2 = params.b2
        lambda_growth = params.lambda_growth
        K = params.K
        R = params.R
        res = params.res
        u1 = params.u1
        u2 = params.u2
        u_t = params.get_u(t)

    # -------------------------------------------------------------------------
    # Numerical Safeguards and Physiological Boundary Enforcement
    # -------------------------------------------------------------------------
    # Enforce non-negative plasma concentration and damage drives
    y1_safe = max(0.0, y1_pk)
    y2_safe = max(0.0, y2_cyto)
    y3_safe = max(0.0, y3_angio)
    y6_safe = max(0.0, y6_resist)

    # Bound macroscopic tumor volume y4 between numerical floor 1e-12 and ceiling 1e6
    y4_safe = np.clip(y4_tumor, 1e-12, 1e6)

    # Bound vascular network support y5 between 0.0 (total devascularization) and 1.0 (intact baseline)
    y5_safe = np.clip(y5_vasc, 0.0, 1.0)

    # Heaviside threshold driving terms: (y1 - c) * H(y1 - c) = max(0.0, y1 - c)
    # Cancer cell damage drive (active when plasma concentration exceeds threshold c1)
    damage_drive_cancer = max(0.0, y1_safe - c1)

    # Endothelial cell damage drive (active when plasma concentration exceeds threshold c2)
    damage_drive_endo = max(0.0, y1_safe - c2)

    # -------------------------------------------------------------------------
    # Derived Biological Rate Functions:
    # -------------------------------------------------------------------------
    # Endothelial compartment destruction rate: N2 = u2 * y3
    N2 = u2 * y3_safe

    # Instantaneous tumor cell kill rate: N1 = exp(-res * y6) * u1 * y2
    # Acquired chemoresistance (y6) exponentially degrades cancer kill efficiency
    resistance_decay = np.exp(-res * np.clip(y6_safe, 0.0, 100.0))
    N1 = resistance_decay * u1 * y2_safe

    # -------------------------------------------------------------------------
    # Differential Equations:
    # -------------------------------------------------------------------------
    # 1. Pharmacokinetic driver: dy1/dt = -(Cl/V)*y1 + u(t)/V
    dy1_dt = -(Cl / V) * y1_safe + (u_t / V)

    # 2. Cytotoxic effect on cancer cells:
    #    dy2/dt = -a1 * exp(-b1 * y2) * y2 + (y1 - c1) * H(y1 - c1)
    #    Note: b1 = -2.24 (negative), so exp(-b1*y2) = exp(+2.24*y2), increasing repair at higher damage
    cancer_repair_exponent = np.clip(-b1 * y2_safe, -50.0, 50.0)
    repair_term_cancer = a1 * np.exp(cancer_repair_exponent) * y2_safe
    dy2_dt = -repair_term_cancer + damage_drive_cancer

    # 3. Antiangiogenic effect on endothelial cells:
    #    dy3/dt = -a2 * exp(-b2 * y3) * y3 + (y1 - c2) * H(y1 - c2) (with b2 = 0 -> dy3/dt = -a2*y3 + drive)
    endo_repair_exponent = np.clip(-b2 * y3_safe, -50.0, 50.0)
    repair_term_endo = a2 * np.exp(endo_repair_exponent) * y3_safe
    dy3_dt = -repair_term_endo + damage_drive_endo

    # 4. Macroscopic tumor burden dynamics (Gompertzian growth with vascular restriction):
    #    dy4/dt = lambda * y5 * log(K / y4) * y4 - N1 * y4
    #    Carrying capacity K = 2,000 mm^3 acts as theoretical growth ceiling
    gompertz_ratio = np.clip(K / y4_safe, 1.0, 1e12)
    gompertzian_growth_drive = lambda_growth * y5_safe * np.log(gompertz_ratio) * y4_safe
    dy4_dt = gompertzian_growth_drive - N1 * y4_safe

    # 5. Vascular network dynamics:
    #    dy5/dt = R - (R + N2) * y5
    #    Baseline intact steady state: R / (R + 0) = 1.0
    dy5_dt = R - (R + N2) * y5_vasc

    # 6. Cumulative emergence of resistance:
    #    dy6/dt = (y1 - c1) * H(y1 - c1)
    dy6_dt = damage_drive_cancer

    return np.array([dy1_dt, dy2_dt, dy3_dt, dy4_dt, dy5_dt, dy6_dt], dtype=float)


# =============================================================================
# 3. NUMERICAL INTEGRATION SETUP
# =============================================================================
def run_simulation(
    params: Optional[PDEfficacyParams] = None,
    y0: Optional[np.ndarray] = None,
    t_end: float = 4368.0,  # 26 weeks (6 months) therapeutic evaluation horizon
    num_points: int = 1500,
    solver_method: str = "LSODA",
) -> Tuple[Any, PDEfficacyParams]:
    """
    Executes high-precision numerical integration of the PD Efficacy ODE system
    using scipy.integrate.solve_ivp.

    Parameters:
        params (PDEfficacyParams, optional): Parameter configuration object.
        y0 (np.ndarray, optional): Initial state vector [y1, y2, y3, y4, y5, y6].
        t_end (float): Simulation duration in hours (default: 4368.0 h = 26 weeks = 6 months).
        num_points (int): Number of dense evaluation points for trajectory resolution.
        solver_method (str): SciPy solver algorithm ('LSODA' or 'Radau' recommended for stiff systems).

    Returns:
        Tuple[OdeResult, PDEfficacyParams]: Integration result from solve_ivp and parameter object.
    """
    if params is None:
        params = PDEfficacyParams()

    # Default initial conditions:
    # y1(0) = 0.0 mg/L   (Initial plasma drug concentration)
    # y2(0) = 0.0        (Initial zero cytotoxic damage)
    # y3(0) = 0.0        (Initial zero antiangiogenic damage)
    # y4(0) = 27.1 mm^3  (Baseline initial tumor burden from Barlesi / Ciccolini RCT, mean = 27.1 mm^3)
    # y5(0) = 1.0        (Baseline intact vascular network support: R / (R + 0) = 1.0)
    # y6(0) = 0.0        (Initial naive chemoresistance state)
    if y0 is None:
        y0 = np.array([0.0, 0.0, 0.0, params.y4_0, 1.0, 0.0], dtype=float)
    else:
        y0 = np.asarray(y0, dtype=float)

    # Simulation timeline bounds
    t_span = (0.0, float(t_end))
    t_eval = np.linspace(t_span[0], t_span[1], num_points)

    # Execute SciPy solve_ivp integration
    sol = solve_ivp(
        fun=system,
        t_span=t_span,
        y0=y0,
        args=(params,),
        t_eval=t_eval,
        method=solver_method,
        rtol=1e-6,
        atol=1e-8,
    )

    if not sol.success:
        raise RuntimeError(f"ODE Integration failed: {sol.message}")

    return sol, params


# =============================================================================
# 4. TRAJECTORY VISUALIZATION DASHBOARD
# =============================================================================
def plot_trajectories(
    sol: Any,
    params: PDEfficacyParams,
    save_path: str = "pd_efficacy_sub_model_trajectory.png",
    show_plot: bool = False,
) -> plt.Figure:
    """
    Extracts ODE solution trajectories and creates a 4-panel publication-grade
    visualization displaying tumor burden, vascular restriction, differential
    damage kinetics, and chemoresistance emergence.

    Parameters:
        sol: ODE solution result object from scipy.integrate.solve_ivp.
        params (PDEfficacyParams): Parameter configuration instance.
        save_path (str): File path for saving the generated chart.
        show_plot (bool): Whether to display the plot interactively.

    Returns:
        matplotlib.figure.Figure: Generated Figure object.
    """
    t = sol.t
    t_weeks = t / 168.0  # Convert hours to weeks (168 h / week)

    y1_pk = sol.y[0]
    y2_cyto = sol.y[1]
    y3_angio = sol.y[2]
    y4_tumor = sol.y[3]
    y5_vasc = sol.y[4]
    y6_resist = sol.y[5]

    # Derived pharmacodynamic rates
    N2 = params.u2 * np.maximum(0.0, y3_angio)
    resistance_decay = np.exp(-params.res * np.clip(y6_resist, 0.0, 100.0))
    N1 = resistance_decay * params.u1 * np.maximum(0.0, y2_cyto)

    # Radiographic imaging delay: V_delayed(t) = y4(t - tau)
    tau_hours = params.tau
    delayed_tumor = np.full_like(y4_tumor, np.nan)
    for i, t_val in enumerate(t):
        if t_val >= tau_hours:
            delayed_tumor[i] = np.interp(t_val - tau_hours, t, y4_tumor)
        else:
            delayed_tumor[i] = y4_tumor[0]

    # Global chart styling
    plt.rcParams.update({
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "legend.fontsize": 9,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "figure.titlesize": 14,
    })

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    fig.suptitle("Ciccolini PD Efficacy Sub-Model: Tumor & Vascular Dynamics Under Chemotherapy", fontweight="bold")

    # -------------------------------------------------------------------------
    # Panel 1 (Top-Left): Macroscopic Tumor Burden Dynamics (y4)
    # -------------------------------------------------------------------------
    ax_tumor = axes[0, 0]
    ax_tumor.plot(t_weeks, y4_tumor, label=r"Actual Tumor Volume $y_4(t)$", color="#B71C1C", lw=2.5)
    ax_tumor.plot(
        t_weeks,
        delayed_tumor,
        label=rf"Delayed Radiographic Scan ($\tau={int(tau_hours/24)}$d / {int(tau_hours)}h)",
        color="#E65100",
        lw=2.0,
        linestyle="--",
    )
    ax_tumor.axhline(params.K, color="#424242", linestyle=":", lw=1.5, label=rf"Carrying Capacity $K={int(params.K)}\,\mathrm{{mm^3}}$")
    ax_tumor.axhline(y4_tumor[0], color="#757575", linestyle="-.", lw=1.2, label=rf"Baseline $y_4(0)={y4_tumor[0]:.1f}\,\mathrm{{mm^3}}$")

    min_idx = int(np.argmin(y4_tumor))
    min_vol = y4_tumor[min_idx]
    min_wk = t_weeks[min_idx]
    ax_tumor.plot(min_wk, min_vol, "o", color="#B71C1C", markersize=7)
    ax_tumor.annotate(
        f"Nadir: {min_vol:.1f} mm³\n(Week {min_wk:.1f})",
        xy=(min_wk, min_vol),
        xytext=(min_wk + 1.2, min_vol + 120),
        arrowprops=dict(facecolor="#B71C1C", shrink=0.08, width=1.5, headwidth=6),
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFEBEE", ec="#B71C1C", lw=1),
        fontsize=8.5,
    )

    ax_tumor.set_title(r"1. Macroscopic Tumor Burden ($y_4$) [Gompertzian Decay & Nadir]")
    ax_tumor.set_xlabel("Time (weeks)")
    ax_tumor.set_ylabel(r"Tumor Volume ($\mathrm{mm^3}$)")
    ax_tumor.grid(True, linestyle="--", alpha=0.6)
    ax_tumor.legend(loc="upper left", framealpha=0.9)

    # -------------------------------------------------------------------------
    # Panel 2 (Top-Right): Vascular Network Support (y5) & Endothelial Kill (N2)
    # -------------------------------------------------------------------------
    ax_vasc = axes[0, 1]
    color_vasc = "#1565C0"
    ax_vasc.plot(t_weeks, y5_vasc, label=r"Vascular Support $y_5(t)$", color=color_vasc, lw=2.5)
    ax_vasc.axhline(1.0, color="#757575", linestyle=":", lw=1.2, label="Intact Baseline ($y_5=1.0$)")
    ax_vasc.set_ylabel("Vascular Network Support $y_5$ (normalized)", color=color_vasc)
    ax_vasc.tick_params(axis="y", labelcolor=color_vasc)
    ax_vasc.set_ylim(-0.05, 1.15)
    ax_vasc.grid(True, linestyle="--", alpha=0.6)

    ax_n2 = ax_vasc.twinx()
    color_n2 = "#6A1B9A"
    ax_n2.plot(t_weeks, N2, label=r"Endothelial Kill $N_2=u_2 y_3$", color=color_n2, lw=2.0, linestyle="-.")
    ax_n2.set_ylabel(r"Endothelial Kill Rate $N_2$ ($\mathrm{h^{-1}}$)", color=color_n2)
    ax_n2.tick_params(axis="y", labelcolor=color_n2)

    lines_1, labels_1 = ax_vasc.get_legend_handles_labels()
    lines_2, labels_2 = ax_n2.get_legend_handles_labels()
    ax_vasc.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper right", framealpha=0.9)
    ax_vasc.set_title(r"2. Vascular Dynamics ($y_5$) & Endothelial Suppression ($N_2$)")
    ax_vasc.set_xlabel("Time (weeks)")

    # -------------------------------------------------------------------------
    # Panel 3 (Bottom-Left): Differential Cellular Damage (y2 vs y3)
    # -------------------------------------------------------------------------
    ax_dam = axes[1, 0]
    ax_dam.plot(t_weeks, y2_cyto, label=rf"Cytotoxic Damage $y_2$ ($a_1={params.a1}, b_1={params.b1}$)", color="#E65100", lw=2.3)
    ax_dam.plot(t_weeks, y3_angio, label=rf"Antiangiogenic Damage $y_3$ ($a_2={params.a2}$)", color="#00897B", lw=2.3)
    ax_dam.set_title("3. Differential Chemosensitivity ($y_2$ Cancer vs. $y_3$ Endothelial)")
    ax_dam.set_xlabel("Time (weeks)")
    ax_dam.set_ylabel("Cellular Damage (Arbitrary Units)")
    ax_dam.grid(True, linestyle="--", alpha=0.6)
    ax_dam.legend(loc="upper right", framealpha=0.9)

    # -------------------------------------------------------------------------
    # Panel 4 (Bottom-Right): PK Driver (y1) & Chemoresistance Emergence (y6, N1)
    # -------------------------------------------------------------------------
    ax_pk = axes[1, 1]
    color_pk = "#2E7D32"
    ax_pk.plot(t_weeks, y1_pk, label=r"Plasma Concentration $y_1(t)$", color=color_pk, lw=2.5)
    ax_pk.axhline(params.c1, color="#D84315", linestyle="--", lw=1.2, label=rf"Cancer Threshold $c_1={params.c1}\,\mathrm{{mg/L}}$")
    ax_pk.set_ylabel("Drug Concentration $y_1$ (mg/L)", color=color_pk)
    ax_pk.tick_params(axis="y", labelcolor=color_pk)
    ax_pk.grid(True, linestyle="--", alpha=0.6)

    ax_res = ax_pk.twinx()
    color_res = "#4E342E"
    ax_res.plot(t_weeks, y6_resist, label=r"Resistance Index $y_6(t)$", color=color_res, lw=2.0, linestyle="-.")
    ax_res.plot(t_weeks, N1, label=r"Instantaneous Kill $N_1=e^{-\mathrm{res}\cdot y_6} u_1 y_2$", color="#AD1457", lw=1.8, linestyle=":")
    ax_res.set_ylabel(r"Resistance Index $y_6$ / Kill Rate $N_1$", color=color_res)
    ax_res.tick_params(axis="y", labelcolor=color_res)

    lines_pk, labels_pk = ax_pk.get_legend_handles_labels()
    lines_res, labels_res = ax_res.get_legend_handles_labels()
    ax_pk.legend(lines_pk + lines_res, labels_pk + labels_res, loc="upper right", framealpha=0.9)
    ax_pk.set_title(r"4. PK Driver ($y_1$) & Resistance Dampening ($y_6, N_1$)")
    ax_pk.set_xlabel("Time (weeks)")

    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"Trajectory visualization successfully saved to: {save_path}")

    if show_plot:
        plt.show()

    return fig


# =============================================================================
# 5. STANDALONE VERIFICATION EXECUTION
# =============================================================================
if __name__ == "__main__":
    print("=" * 78)
    print("Ciccolini PD Efficacy Sub-Model: Simulation & Verification")
    print("=" * 78)

    # 1. Instantiate configuration dataclass with nominal parameters
    model_params = PDEfficacyParams()
    print("Parameters Loaded (Nominal Values):")
    for key, val in model_params.to_dict().items():
        if key != "u_func":
            print(f"  - {key:15s}: {val}")

    # 2. Run numerical integration over 26-week horizon (4368 hours)
    print("\nIntegrating ODE system with scipy.integrate.solve_ivp (LSODA)...")
    solution, executed_params = run_simulation(
        params=model_params,
        t_end=4368.0,
        num_points=1500,
        solver_method="LSODA",
    )

    print(f"Integration Status  : {'SUCCESS' if solution.success else 'FAILED'}")
    print(f"Total Time Steps    : {len(solution.t)}")
    print(f"Final Time Evaluated: {solution.t[-1]:.1f} hours ({solution.t[-1]/168:.1f} weeks / {solution.t[-1]/24:.1f} days)")

    # 3. Output key state summaries
    y1_fin = solution.y[0, -1]
    y2_fin = solution.y[1, -1]
    y3_fin = solution.y[2, -1]
    y4_fin = solution.y[3, -1]
    y5_fin = solution.y[4, -1]
    y6_fin = solution.y[5, -1]
    min_tumor = np.min(solution.y[3])
    min_tumor_time = solution.t[np.argmin(solution.y[3])] / 168.0

    print("\nSimulation Results Summary:")
    print(f"  - Initial Tumor Volume (y4)     : {solution.y[3, 0]:.2f} mm^3")
    print(f"  - Minimum Tumor Volume (Nadir)  : {min_tumor:.2f} mm^3 (at Week {min_tumor_time:.2f})")
    print(f"  - Final Tumor Volume (y4)       : {y4_fin:.2f} mm^3 (Carrying Capacity K = {model_params.K:.0f} mm^3)")
    print(f"  - Final Vascular Support (y5)   : {y5_fin:.4f} (Baseline = 1.0)")
    print(f"  - Final Resistance Index (y6)   : {y6_fin:.2f}")
    print(f"  - Final Plasma Conc (y1)        : {y1_fin:.4f} mg/L")

    # 4. Generate publication-grade trajectory figure
    plot_trajectories(
        sol=solution,
        params=executed_params,
        save_path="pd_efficacy_sub_model_trajectory.png",
        show_plot=False,
    )
    print("=" * 78)
