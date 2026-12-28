"""
full_pk_pd_model_actual.py
==========================
Unified Full PK/PD Coupled Mathematical Model for Metronomic Oral Vinorelbine.

Scientific Overview & Multi-Scale Architecture:
------------------------------------------------
This module provides a fully coupled ordinary differential equation (ODE) modeling
environment integrating three distinct physiological and pharmacological sub-models:

  1. Pharmacokinetics (PK): 3-compartment linear open disposition model with first-order
     oral absorption and distribution lag (Variol et al., 2002).
  2. Pharmacodynamics (PD) Toxicity: 5-compartment semi-mechanistic granulopoiesis
     cascade mapping bone marrow myelosuppression and neutropenia (Friberg et al., 2002).
  3. Pharmacodynamics (PD) Efficacy: 5-compartment tumor-angiogenesis dynamics with
     Gompertzian growth, vascular carrying capacity constraints, differential
     chemosensitivity, and chemoresistance emergence (Ciccolini et al., 2017; Barlesi et al., 2010).

Master Coupled State Vector (14 Compartments):
----------------------------------------------
  Pharmacokinetics (PK):
    y[0]  -> q_depot       : Drug mass at gastrointestinal absorption site (mg)
    y[1]  -> q_c           : Drug mass in central vascular / intravascular space (mg)
    y[2]  -> q_p2          : Drug mass in shallow peripheral tissue (mg)
    y[3]  -> q_p3          : Drug mass in deep peripheral tissue reservoir (mg)

  PD Toxicity (Friberg Granulopoiesis):
    y[4]  -> PROL          : Proliferating bone marrow hematopoietic stem pool (10^9 cells/L)
    y[5]  -> TR1           : Non-mitotic transit maturation stage 1 - myelocytes (10^9 cells/L)
    y[6]  -> TR2           : Non-mitotic transit maturation stage 2 - metamyelocytes (10^9 cells/L)
    y[7]  -> TR3           : Non-mitotic transit maturation stage 3 - band cells (10^9 cells/L)
    y[8]  -> CIRC          : Systemic circulating functional neutrophils (10^9 cells/L)

  PD Efficacy (Ciccolini Tumor-Angiogenesis Dynamics & Gompertz Growth):
    y[9]  -> y_dam_cyto   : Accumulated cytotoxic cellular damage in cancer cells (dimensionless)
    y[10] -> y_dam_angio  : Accumulated antiangiogenic damage in endothelial cells (dimensionless)
    y[11] -> N            : Macroscopic tumor volume (mm^3) / population under Gompertz growth
    y[12] -> y_vasc       : Normalized endothelial vascular network support capacity (0 to 1)
    y[13] -> y_res        : Cumulative index of acquired phenotypic chemoresistance

Gompertzian Growth Equation:
----------------------------
  dN/dt = r * N * ln(K / N) - N1 * N
  where:
    r   = lambda_growth * y_vasc   (Intrinsic proliferation rate constrained by vascular network)
    K   = Carrying capacity (fixed anatomical ceiling K = 2000.0 mm^3)
    N1  = exp(-res * y_res) * u1 * y_dam_cyto (Cytotoxic tumor kill modulated by resistance)

Dosing Protocols Evaluated:
---------------------------
  1. Barbolosi Schedule (OVTP): 60 mg (Day 1), 30 mg (Day 2), 60 mg (Day 4) weekly.
  2. TEMPO LUNG Schedule: 50 mg (Day 1), 50 mg (Day 3), 50 mg (Day 5) weekly.

Clinical Endpoints:
-------------------
  - Longitudinal daily neutrophil count CIRC(t) and tumor volume N(t) across 6-12 months.
  - Grade 3/4 Neutropenia incidence (CTCAE v5.0: CIRC_nadir < 1.0 x 10^9 cells/L).
  - Disease Progression (RECIST 1.1: >= 20% increase from post-baseline tumor nadir).
  - In silico Kaplan-Meier Progression-Free Survival (PFS) curves.
"""

from dataclasses import dataclass, asdict
from typing import Tuple, Optional, Dict, Any, List, Union
import sys
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =============================================================================
# 1. PARAMETERS & CONFIGURATION DATACLASS
# =============================================================================

@dataclass(frozen=True)
class UnifiedPKPDParams:
    """
    Structured configuration container holding all physiological, pharmacokinetic,
    hematological toxicity, and tumor efficacy constants for the coupled PK/PD system.
    """
    # -------------------------------------------------------------------------
    # 1. Pharmacokinetic (PK) Parameters (3-Compartment Oral Vinorelbine)
    # -------------------------------------------------------------------------
    F: float = 0.360            # Absolute oral bioavailability fraction (36.0%)
    ka: float = 0.481           # First-order oral absorption rate constant (1/h)
    t_lag: float = 0.15         # Absorption lag time (0.15 h = 9 minutes)
    Cl: float = 95.0            # Systemic clearance (L/h, population mean ~95-120 L/h)
    Vc: float = 22.2            # Central distribution volume (L)
    k12: float = 1.39           # Central -> Shallow peripheral rate constant (1/h)
    k21: float = 0.0337         # Shallow peripheral -> Central rate constant (1/h)
    k13: float = 2.46           # Central -> Deep peripheral rate constant (1/h)
    k31: float = 0.402          # Deep peripheral -> Central rate constant (1/h)

    # -------------------------------------------------------------------------
    # 2. Pharmacodynamic (PD) Toxicity Parameters (Friberg Granulopoiesis)
    # -------------------------------------------------------------------------
    MTT: float = 120.0          # Mean Transit Time through marrow maturation stages (hours)
    Circ0: float = 5.05         # Baseline circulating neutrophil count (10^9 cells/L)
    gamma: float = 0.22         # Endogenous cytokine (G-CSF) feedback sensitivity exponent
    Emax: float = 1.0           # Maximum fractional inhibition of marrow stem proliferation
    IC50: float = 8.0           # Plasma concentration producing 50% max myelosuppression (ng/mL)

    # -------------------------------------------------------------------------
    # 3. Pharmacodynamic (PD) Efficacy Parameters (Ciccolini + Gompertzian)
    # -------------------------------------------------------------------------
    a1: float = 447.0           # Cytotoxic repair / chemosensitivity constant on cancer cells
    b1: float = -2.24           # Non-linear saturation parameter for cancer cell repair
    a2: float = 0.155           # Endothelial cell damage / antiangiogenic sensitivity constant
    b2: float = 0.0             # Non-linear saturation parameter for endothelial cell repair
    c1: float = 0.0             # Concentration activation threshold for tumor cytotoxicity (mg/L)
    c2: float = 0.0             # Concentration activation threshold for endothelial damage (mg/L)
    lambda_growth: float = 0.00262  # Innate Gompertzian tumor proliferation rate constant (1/h)
    K: float = 2000.0           # Asymptotic anatomical Gompertzian carrying capacity (mm^3)
    R: float = 1.0              # Baseline endothelial renewal and vascular recovery rate (1/h)
    res: float = 0.0213         # Rate of phenotypic chemoresistance emergence
    u1: float = 1.0             # Efficacy scaling factor converting cytotoxic damage to kill rate
    u2: float = 1.0             # Efficacy scaling factor converting antiangiogenic damage to vascular decay

    # -------------------------------------------------------------------------
    # 4. Initial Baseline Conditions
    # -------------------------------------------------------------------------
    N0: float = 27.1            # Baseline macroscopic tumor volume (mm^3)

    @property
    def k10(self) -> float:
        """First-order systemic elimination rate constant from central compartment (1/h)."""
        return self.Cl / self.Vc

    @property
    def ktr(self) -> float:
        """Hematological transit maturation rate constant: ktr = 4 / MTT (1/h)."""
        return 4.0 / self.MTT

    @property
    def kcirc(self) -> float:
        """Physiological elimination rate of mature neutrophils from circulation (1/h)."""
        return self.ktr

    def to_dict(self) -> Dict[str, Any]:
        """Converts configuration parameters to a standard dictionary."""
        return asdict(self)


# =============================================================================
# 2. MASTER COUPLED ODE SYSTEM
# =============================================================================

def master_pkpd_ode(
    t: float,
    y: np.ndarray,
    params: Union[UnifiedPKPDParams, Dict[str, Any]],
) -> np.ndarray:
    """
    Master continuous ordinary differential equation (ODE) function evaluating the
    derivatives for the fully coupled 14-compartment PK/PD system.

    SciPy-compliant signature: master_pkpd_ode(t, y, params) -> dy/dt

    State Vector Mapping:
    ---------------------
      PK:
        y[0] -> q_depot      : Gastrointestinal absorption depot drug mass (mg)
        y[1] -> q_c          : Central intravascular compartment drug mass (mg)
        y[2] -> q_p2         : Shallow peripheral tissue drug mass (mg)
        y[3] -> q_p3         : Deep peripheral tissue drug mass (mg)
      PD Toxicity (Friberg Granulopoiesis):
        y[4] -> PROL         : Bone marrow stem/proliferating pool (10^9 cells/L)
        y[5] -> TR1          : Maturation transit compartment 1 (10^9 cells/L)
        y[6] -> TR2          : Maturation transit compartment 2 (10^9 cells/L)
        y[7] -> TR3          : Maturation transit compartment 3 (10^9 cells/L)
        y[8] -> CIRC         : Systemic circulating neutrophils (10^9 cells/L)
      PD Efficacy (Ciccolini Tumor-Angiogenesis + Gompertz Growth):
        y[9]  -> y_dam_cyto  : Accumulated cytotoxic damage in tumor cells (dimensionless)
        y[10] -> y_dam_angio : Accumulated antiangiogenic damage in endothelial cells (dimensionless)
        y[11] -> N           : Macroscopic tumor burden volume (mm^3)
        y[12] -> y_vasc      : Endothelial vascular support capacity (normalized 0 to 1)
        y[13] -> y_res       : Acquired phenotypic chemoresistance index (dimensionless)

    Inter-Submodel Data Passing & Mechanistic Coupling:
    ---------------------------------------------------
      1. PK -> PD Toxicity:
         Central drug mass q_c is converted to plasma concentration in ng/mL:
           Cp_ng_ml(t) = max(0, q_c / Vc) * 1000.0 (ng/mL)
         This drives the cytotoxic inhibition on proliferating bone marrow stem cells:
           Edrug(t) = (Emax * Cp_ng_ml) / (Cp_ng_ml + IC50)

      2. PK -> PD Efficacy:
         Central drug mass q_c is converted to plasma concentration in mg/L:
           Cp_mg_L(t) = max(0, q_c / Vc) (mg/L)
         This drives both cancer cell damage and endothelial vascular damage:
           drive_cyto  = max(0, Cp_mg_L - c1)
           drive_angio = max(0, Cp_mg_L - c2)

      3. PD Toxicity Internal Dynamics:
         Circulating neutrophil depletion below Circ0 triggers G-CSF feedback:
           feedback(t) = (Circ0 / max(CIRC, 1e-12)) ** gamma
         accelerating stem proliferation: PROL' = ktr*PROL*feedback*(1 - Edrug) - ktr*PROL.

      4. PD Efficacy Internal Dynamics & Gompertz Growth:
         Tumor population N grows via Gompertzian kinetics:
           dN/dt = r * N * ln(K / N) - N1 * N
         where the intrinsic growth rate r is dynamically restricted by vascular support:
           r = lambda_growth * y_vasc
         and cytotoxic kill is exponentially dampened by chemoresistance:
           N1 = exp(-res * y_res) * u1 * y_dam_cyto
         Vascular support y_vasc is decayed by antiangiogenic damage:
           dy_vasc/dt = R - (R + u2 * y_dam_angio) * y_vasc

    Returns:
        np.ndarray: Length-14 array of continuous time derivatives dy/dt.
    """
    # -------------------------------------------------------------------------
    # STEP 1: Unpack State Variables
    # -------------------------------------------------------------------------
    q_depot, q_c, q_p2, q_p3 = y[0], y[1], y[2], y[3]
    PROL, TR1, TR2, TR3, CIRC = y[4], y[5], y[6], y[7], y[8]
    y_dam_cyto, y_dam_angio, N, y_vasc, y_res = y[9], y[10], y[11], y[12], y[13]

    # -------------------------------------------------------------------------
    # STEP 2: Extract Parameters
    # -------------------------------------------------------------------------
    if isinstance(params, dict):
        ka = float(params.get("ka", 0.481))
        Cl = float(params.get("Cl", 95.0))
        Vc = float(params.get("Vc", 22.2))
        k12 = float(params.get("k12", 1.39))
        k21 = float(params.get("k21", 0.0337))
        k13 = float(params.get("k13", 2.46))
        k31 = float(params.get("k31", 0.402))
        k10 = Cl / Vc

        MTT = float(params.get("MTT", 120.0))
        Circ0 = float(params.get("Circ0", 5.05))
        gamma = float(params.get("gamma", 0.22))
        Emax = float(params.get("Emax", 1.0))
        IC50 = float(params.get("IC50", 8.0))
        ktr = 4.0 / MTT
        kcirc = ktr

        a1 = float(params.get("a1", 447.0))
        b1 = float(params.get("b1", -2.24))
        a2 = float(params.get("a2", 0.155))
        b2 = float(params.get("b2", 0.0))
        c1 = float(params.get("c1", 0.0))
        c2 = float(params.get("c2", 0.0))
        lambda_growth = float(params.get("lambda_growth", params.get("lambda", 0.00262)))
        K = float(params.get("K", 2000.0))
        R = float(params.get("R", 1.0))
        res = float(params.get("res", 0.0213))
        u1 = float(params.get("u1", 1.0))
        u2 = float(params.get("u2", 1.0))
    else:
        ka = params.ka
        Cl = params.Cl
        Vc = params.Vc
        k12 = params.k12
        k21 = params.k21
        k13 = params.k13
        k31 = params.k31
        k10 = params.k10

        MTT = params.MTT
        Circ0 = params.Circ0
        gamma = params.gamma
        Emax = params.Emax
        IC50 = params.IC50
        ktr = params.ktr
        kcirc = params.kcirc

        a1 = params.a1
        b1 = params.b1
        a2 = params.a2
        b2 = params.b2
        c1 = params.c1
        c2 = params.c2
        lambda_growth = params.lambda_growth
        K = params.K
        R = params.R
        res = params.res
        u1 = params.u1
        u2 = params.u2

    # -------------------------------------------------------------------------
    # STEP 3: Pharmacokinetic (PK) Differential Equations
    # -------------------------------------------------------------------------
    # Enforce non-negative masses for numerical stability
    q_depot_safe = max(0.0, q_depot)
    q_c_safe     = max(0.0, q_c)
    q_p2_safe    = max(0.0, q_p2)
    q_p3_safe    = max(0.0, q_p3)

    # 1. Oral depot absorption rate
    dq_depot_dt = -ka * q_depot_safe

    # 2. Central vascular compartment mass derivative
    dq_c_dt = ka * q_depot_safe - (k10 + k12 + k13) * q_c_safe + k21 * q_p2_safe + k31 * q_p3_safe

    # 3. Shallow peripheral tissue compartment mass derivative
    dq_p2_dt = k12 * q_c_safe - k21 * q_p2_safe

    # 4. Deep peripheral tissue reservoir mass derivative
    dq_p3_dt = k13 * q_c_safe - k31 * q_p3_safe

    # -------------------------------------------------------------------------
    # STEP 4: Data Passing from PK -> PD Toxicity & Efficacy
    # -------------------------------------------------------------------------
    # Calculate central plasma concentration in ng/mL for PD Toxicity
    # Conversion: (mg / L) * 1000 = ng/mL
    Cp_ng_ml = (q_c_safe / Vc) * 1000.0

    # Calculate central plasma concentration in mg/L (ug/mL) for PD Efficacy
    Cp_mg_L = q_c_safe / Vc

    # -------------------------------------------------------------------------
    # STEP 5: PD Toxicity (Friberg Myelosuppression) Differential Equations
    # -------------------------------------------------------------------------
    CIRC_safe = max(1e-12, CIRC)
    PROL_safe = max(0.0, PROL)
    TR1_safe  = max(0.0, TR1)
    TR2_safe  = max(0.0, TR2)
    TR3_safe  = max(0.0, TR3)

    # Endogenous G-CSF feedback amplification loop
    feedback = (Circ0 / CIRC_safe) ** gamma

    # Drug-induced mitotic inhibition on proliferating precursor pool
    Edrug = (Emax * Cp_ng_ml) / (Cp_ng_ml + IC50)

    # Proliferating pool rate of change
    dPROL_dt = ktr * PROL_safe * feedback * (1.0 - Edrug) - ktr * PROL_safe

    # Maturation transit chain rates of change
    dTR1_dt = ktr * PROL_safe - ktr * TR1_safe
    dTR2_dt = ktr * TR1_safe  - ktr * TR2_safe
    dTR3_dt = ktr * TR2_safe  - ktr * TR3_safe

    # Systemic circulating neutrophil rate of change
    dCIRC_dt = ktr * TR3_safe - kcirc * CIRC_safe

    # -------------------------------------------------------------------------
    # STEP 6: PD Efficacy (Ciccolini Tumor-Angiogenesis + Gompertz) Equations
    # -------------------------------------------------------------------------
    y_dam_cyto_safe  = max(0.0, y_dam_cyto)
    y_dam_angio_safe = max(0.0, y_dam_angio)
    y_res_safe       = max(0.0, y_res)
    N_safe           = np.clip(N, 1e-12, 1e6)
    y_vasc_safe      = np.clip(y_vasc, 0.0, 1.0)

    # Activation threshold drives
    drive_cyto  = max(0.0, Cp_mg_L - c1)
    drive_angio = max(0.0, Cp_mg_L - c2)

    # 1. Cytotoxic damage accumulation on tumor cells:
    #    dy_dam_cyto/dt = -a1 * exp(-b1 * y_dam_cyto) * y_dam_cyto + (Cp - c1)
    cancer_repair_exponent = np.clip(-b1 * y_dam_cyto_safe, -20.0, 20.0)
    repair_term_cancer = a1 * np.exp(cancer_repair_exponent) * y_dam_cyto_safe
    dy_dam_cyto_dt = -repair_term_cancer + drive_cyto

    # 2. Antiangiogenic damage accumulation on endothelial cells:
    #    dy_dam_angio/dt = -a2 * exp(-b2 * y_dam_angio) * y_dam_angio + (Cp - c2)
    endo_repair_exponent = np.clip(-b2 * y_dam_angio_safe, -20.0, 20.0)
    repair_term_endo = a2 * np.exp(endo_repair_exponent) * y_dam_angio_safe
    dy_dam_angio_dt = -repair_term_endo + drive_angio

    # Effective kill and vascular decay rates
    # Chemoresistance exponentially dampens cytotoxic tumor kill efficiency
    resistance_factor = np.exp(-res * np.clip(y_res_safe, 0.0, 50.0))
    N1 = resistance_factor * u1 * y_dam_cyto_safe
    N2 = u2 * y_dam_angio_safe

    # 3. Gompertzian tumor population growth dynamics:
    #    dN/dt = r * N * ln(K / N) - N1 * N
    #    where r is the intrinsic growth rate dynamically restricted by vascular network support y_vasc
    gompertz_ratio = np.clip(K / N_safe, 1.0, 1e12)
    gompertzian_growth_drive = lambda_growth * y_vasc_safe * np.log(gompertz_ratio) * N_safe
    dN_dt = gompertzian_growth_drive - N1 * N_safe

    # 4. Endothelial vascular network renewal & damage decay
    dy_vasc_dt = R - (R + N2) * y_vasc_safe

    # 5. Phenotypic resistance accumulation driven by drug exposure
    dy_res_dt = drive_cyto

    # -------------------------------------------------------------------------
    # STEP 7: Pack and Return Full Derivatives Vector
    # -------------------------------------------------------------------------
    return np.array([
        dq_depot_dt, dq_c_dt, dq_p2_dt, dq_p3_dt,
        dPROL_dt, dTR1_dt, dTR2_dt, dTR3_dt, dCIRC_dt,
        dy_dam_cyto_dt, dy_dam_angio_dt, dN_dt, dy_vasc_dt, dy_res_dt
    ], dtype=float)


# =============================================================================
# 3. DOSING SCHEDULE PROTOCOLS
# =============================================================================

@dataclass
class DosingEvent:
    """Represents a single oral administration event."""
    time_hours: float       # Time of administration in hours
    dose_mg: float          # Administered nominal dose in mg
    day_label: str          # Descriptive clinical day label (e.g. 'Day 1')


def generate_barbolosi_schedule(
    horizon_weeks: int = 26,
) -> List[DosingEvent]:
    """
    Generates the metronomic Barbolosi / OVTP dosing schedule:
      - Day 1 (0 h):   60 mg
      - Day 2 (24 h):  30 mg
      - Day 4 (72 h):  60 mg
    Weekly total: 150 mg/week repeated for `horizon_weeks`.

    Parameters:
        horizon_weeks (int): Number of 7-day weekly cycles (default: 26 weeks = 6 months).

    Returns:
        List[DosingEvent]: Chronologically sorted list of dosing administration events.
    """
    events = []
    for week in range(horizon_weeks):
        t_base = week * 168.0  # 168 hours per 7-day cycle
        events.append(DosingEvent(time_hours=t_base + 0.0,  dose_mg=60.0, day_label=f"W{week+1}_D1_60mg"))
        events.append(DosingEvent(time_hours=t_base + 24.0, dose_mg=30.0, day_label=f"W{week+1}_D2_30mg"))
        events.append(DosingEvent(time_hours=t_base + 72.0, dose_mg=60.0, day_label=f"W{week+1}_D4_60mg"))
    return sorted(events, key=lambda e: e.time_hours)


def generate_tempo_lung_schedule(
    horizon_weeks: int = 26,
) -> List[DosingEvent]:
    """
    Generates the TEMPO LUNG clinical trial dosing schedule (Barlesi et al., 2010):
      - Day 1 (0 h):   50 mg
      - Day 3 (48 h):  50 mg
      - Day 5 (96 h):  50 mg
    Weekly total: 150 mg/week repeated for `horizon_weeks`.

    Parameters:
        horizon_weeks (int): Number of 7-day weekly cycles (default: 26 weeks = 6 months).

    Returns:
        List[DosingEvent]: Chronologically sorted list of dosing administration events.
    """
    events = []
    for week in range(horizon_weeks):
        t_base = week * 168.0  # 168 hours per 7-day cycle
        events.append(DosingEvent(time_hours=t_base + 0.0,  dose_mg=50.0, day_label=f"W{week+1}_D1_50mg"))
        events.append(DosingEvent(time_hours=t_base + 48.0, dose_mg=50.0, day_label=f"W{week+1}_D3_50mg"))
        events.append(DosingEvent(time_hours=t_base + 96.0, dose_mg=50.0, day_label=f"W{week+1}_D5_50mg"))
    return sorted(events, key=lambda e: e.time_hours)


# =============================================================================
# 4. PIECEWISE-CONTINUOUS COUPLED SOLVER WITH DISCRETE DOSING EVENTS
# =============================================================================

def solve_patient_trajectory(
    params: UnifiedPKPDParams,
    dosing_schedule: List[DosingEvent],
    horizon_hours: float = 4368.0,  # 26 weeks = 182 days
    solver_method: str = "LSODA",
    rtol: float = 1e-4,
    atol: float = 1e-6,
) -> Dict[str, np.ndarray]:
    """
    Solves the continuous coupled 14-compartment ODE trajectory for an individual
    virtual patient across discrete oral dosing administration boundaries using
    scipy.integrate.solve_ivp with the high-performance LSODA algorithm.

    At each dose time t_k, oral bioavailable mass (F * dose_mg) is added to the
    gastrointestinal depot state y[0] (q_depot), and the continuous ODE system
    is integrated forward to the next dosing event.

    Parameters:
        params (UnifiedPKPDParams): Individualized parameter block.
        dosing_schedule (List[DosingEvent]): List of planned dosing events.
        horizon_hours (float): Total simulation horizon in hours.
        solver_method (str): ODE integration method for solve_ivp (default: 'LSODA').
        rtol (float): Relative solver tolerance.
        atol (float): Absolute solver tolerance.

    Returns:
        Dict[str, np.ndarray]: Dictionary containing time vectors and all 14 state trajectories.
    """
    # Daily evaluation grid (every 24 hours)
    t_daily = np.arange(0.0, horizon_hours + 1.0, 24.0)

    # Initial state vector at t = 0 (before initial dose)
    # y = [q_depot, q_c, q_p2, q_p3, PROL, TR1, TR2, TR3, CIRC, y_dam_cyto, y_dam_angio, N, y_vasc, y_res]
    y_current = np.array([
        0.0,                # q_depot = 0
        0.0,                # q_c = 0
        0.0,                # q_p2 = 0
        0.0,                # q_p3 = 0
        params.Circ0,       # PROL = Circ0 (steady state baseline)
        params.Circ0,       # TR1 = Circ0
        params.Circ0,       # TR2 = Circ0
        params.Circ0,       # TR3 = Circ0
        params.Circ0,       # CIRC = Circ0
        0.0,                # y_dam_cyto = 0
        0.0,                # y_dam_angio = 0
        params.N0,          # N = baseline tumor volume (mm^3)
        1.0,                # y_vasc = 1.0 (intact baseline vascular support)
        0.0                 # y_res = 0.0 (no baseline resistance)
    ], dtype=float)

    # Build unique integration interval endpoints from dosing events
    doses_by_time: Dict[float, float] = {}
    for d in dosing_schedule:
        if d.time_hours < horizon_hours:
            doses_by_time[d.time_hours] = doses_by_time.get(d.time_hours, 0.0) + d.dose_mg

    boundaries = sorted(list(set([0.0] + list(doses_by_time.keys()) + [horizon_hours])))

    all_t: List[np.ndarray] = []
    all_y: List[np.ndarray] = []

    for i in range(len(boundaries) - 1):
        t_start = boundaries[i]
        t_end = boundaries[i + 1]

        if t_end <= t_start:
            continue

        # Apply oral dose ingestion at t_start if a dose event is scheduled
        if t_start in doses_by_time:
            dose_val = doses_by_time[t_start]
            # Drug entering gastrointestinal absorption depot = F * dose_mg
            y_current[0] += params.F * dose_val

        # Numerical integration across current piecewise interval with solve_ivp
        sol = solve_ivp(
            fun=lambda t, y: master_pkpd_ode(t, y, params),
            t_span=(t_start, t_end),
            y0=y_current,
            method=solver_method,
            rtol=rtol,
            atol=atol,
        )

        if not sol.success:
            # Fallback to Radau if LSODA encounters local stiffness
            sol = solve_ivp(
                fun=lambda t, y: master_pkpd_ode(t, y, params),
                t_span=(t_start, t_end),
                y0=y_current,
                method="Radau",
                rtol=rtol * 10,
                atol=atol * 10,
            )

        # Store trajectory segment (avoid duplicate boundary points)
        if len(all_t) > 0:
            all_t.append(sol.t[1:])
            all_y.append(sol.y[:, 1:])
        else:
            all_t.append(sol.t)
            all_y.append(sol.y)

        # Advance state to next interval
        y_current = sol.y[:, -1].copy()

    # Concatenate all piecewise solution segments
    t_full = np.concatenate(all_t)
    y_full = np.concatenate(all_y, axis=1)

    # Interpolate cleanly onto exact daily grid (every 24 h)
    daily_interpolated_y = np.zeros((14, len(t_daily)))
    for c in range(14):
        daily_interpolated_y[c, :] = np.interp(t_daily, t_full, y_full[c, :])

    return {
        "time_hours": t_daily,
        "time_days": t_daily / 24.0,
        "time_weeks": t_daily / 168.0,
        "q_depot": daily_interpolated_y[0, :],
        "q_c": daily_interpolated_y[1, :],
        "q_p2": daily_interpolated_y[2, :],
        "q_p3": daily_interpolated_y[3, :],
        "Cp_ng_ml": (daily_interpolated_y[1, :] / params.Vc) * 1000.0,
        "Cp_mg_L": daily_interpolated_y[1, :] / params.Vc,
        "PROL": daily_interpolated_y[4, :],
        "TR1": daily_interpolated_y[5, :],
        "TR2": daily_interpolated_y[6, :],
        "TR3": daily_interpolated_y[7, :],
        "CIRC": daily_interpolated_y[8, :],
        "y_dam_cyto": daily_interpolated_y[9, :],
        "y_dam_angio": daily_interpolated_y[10, :],
        "tumor_volume_N": daily_interpolated_y[11, :],
        "y_vasc": daily_interpolated_y[12, :],
        "y_res": daily_interpolated_y[13, :],
    }


# =============================================================================
# 5. MONTE CARLO VIRTUAL PATIENT COHORT GENERATOR (N >= 100)
# =============================================================================

@dataclass
class VirtualPatient:
    """Represents an individualized virtual patient with sampled parameters and simulated outcomes."""
    patient_id: int
    params: UnifiedPKPDParams
    schedule_name: str
    results: Dict[str, np.ndarray]
    nadir_neutrophil: float
    grade_3_4_neutropenia: bool
    progression_time_days: float
    progression_time_weeks: float
    progressed: bool
    best_tumor_ratio: float
    dcr_achieved: bool


def generate_virtual_cohort_parameters(
    n_patients: int = 100,
    seed: int = 42,
) -> List[UnifiedPKPDParams]:
    """
    Generates a virtual patient cohort by sampling inter-individual variability (IIV)
    specifically across:
      1. Systemic Clearance (Cl): Lognormal distribution (Mean = 95.0 L/h, CV = 35%)
      2. Baseline Tumor Mass / Volume (N0): Lognormal distribution (Mean = 27.1 mm^3, CV = 30%)
      3. Maturation Transit Time (MTT): Lognormal distribution (Mean = 120.0 h, CV = 15%)
      4. Baseline Neutrophils (Circ0): Lognormal distribution (Mean = 5.05 x 10^9/L, CV = 20%)
      5. Chemosensitivity (a1, a2): Lognormal distributions (RSE = 22%, 23%)
      6. Intrinsic Growth Rate (lambda): Lognormal distribution (RSE = 10%)

    Parameters:
        n_patients (int): Number of virtual patients to generate (>= 100).
        seed (int): Random number generator seed.

    Returns:
        List[UnifiedPKPDParams]: List of individualized parameter dataclasses.
    """
    rng = np.random.default_rng(seed)

    # Population parameter baselines
    pop_Cl = 95.0
    pop_N0 = 27.1
    pop_MTT = 120.0
    pop_Circ0 = 5.05
    pop_a1 = 447.0
    pop_a2 = 0.155
    pop_lambda = 0.00262
    pop_IC50 = 8.0

    # Log-normal standard deviations (omega = sqrt(ln(1 + CV^2)))
    omega_Cl = np.sqrt(np.log(1.0 + 0.35**2))
    omega_N0 = np.sqrt(np.log(1.0 + 0.30**2))
    omega_MTT = np.sqrt(np.log(1.0 + 0.15**2))
    omega_Circ0 = np.sqrt(np.log(1.0 + 0.20**2))
    omega_a1 = np.sqrt(np.log(1.0 + 0.22**2))
    omega_a2 = np.sqrt(np.log(1.0 + 0.23**2))
    omega_lambda = np.sqrt(np.log(1.0 + 0.10**2))
    omega_IC50 = np.sqrt(np.log(1.0 + 0.25**2))

    # Sample standard normal perturbations eta ~ N(0, 1)
    eta_Cl = rng.normal(0.0, omega_Cl, n_patients)
    eta_N0 = rng.normal(0.0, omega_N0, n_patients)
    eta_MTT = rng.normal(0.0, omega_MTT, n_patients)
    eta_Circ0 = rng.normal(0.0, omega_Circ0, n_patients)
    eta_a1 = rng.normal(0.0, omega_a1, n_patients)
    eta_a2 = rng.normal(0.0, omega_a2, n_patients)
    eta_lambda = rng.normal(0.0, omega_lambda, n_patients)
    eta_IC50 = rng.normal(0.0, omega_IC50, n_patients)

    patient_params_list = []
    for i in range(n_patients):
        cl_i = float(np.clip(pop_Cl * np.exp(eta_Cl[i]), 35.0, 250.0))
        n0_i = float(np.clip(pop_N0 * np.exp(eta_N0[i]), 8.0, 80.0))
        mtt_i = float(np.clip(pop_MTT * np.exp(eta_MTT[i]), 75.0, 180.0))
        circ0_i = float(np.clip(pop_Circ0 * np.exp(eta_Circ0[i]), 2.5, 9.0))
        a1_i = float(np.clip(pop_a1 * np.exp(eta_a1[i]), 120.0, 850.0))
        a2_i = float(np.clip(pop_a2 * np.exp(eta_a2[i]), 0.05, 0.40))
        lambda_i = float(np.clip(pop_lambda * np.exp(eta_lambda[i]), 0.0016, 0.0045))
        ic50_i = float(np.clip(pop_IC50 * np.exp(eta_IC50[i]), 3.0, 20.0))

        p = UnifiedPKPDParams(
            Cl=cl_i,
            N0=n0_i,
            MTT=mtt_i,
            Circ0=circ0_i,
            a1=a1_i,
            a2=a2_i,
            lambda_growth=lambda_i,
            IC50=ic50_i,
            Vc=22.2,
            ka=0.481,
            F=0.360,
            K=2000.0,
            R=1.0,
            res=0.0213,
            u1=1.0,
            u2=1.0,
            gamma=0.22,
            Emax=1.0,
        )
        patient_params_list.append(p)

    return patient_params_list


# =============================================================================
# 6. RECIST 1.1 EXTRACTION & TOXICITY ENDPOINT EVALUATION
# =============================================================================

def evaluate_patient_endpoints(
    patient_id: int,
    params: UnifiedPKPDParams,
    schedule_name: str,
    traj: Dict[str, np.ndarray],
    horizon_days: float = 182.0,
) -> VirtualPatient:
    """
    Extracts clinical hematological toxicity and RECIST 1.1 disease progression
    endpoints for an individual patient trajectory.

    Disease Progression Criterion:
      A >= 20% increase in tumor volume from the post-baseline nadir:
        Progression if N(t) >= 1.20 * N_nadir(t)

    Grade 3/4 Neutropenia Criterion:
      Minimum circulating neutrophil count CIRC_nadir < 1.0 x 10^9 cells/L.
    """
    t_days = traj["time_days"]
    circ_array = traj["CIRC"]
    tumor_array = traj["tumor_volume_N"]

    # 1. Toxicity Endpoint: Nadir neutrophil count & Grade 3/4 classification
    nadir_neutrophil = float(np.min(circ_array))
    grade_3_4_neutropenia = bool(nadir_neutrophil < 1.0)  # CTCAE Grade 3/4 threshold: < 1.0 x 10^9/L

    # 2. Efficacy Endpoint: RECIST 1.1 Progression
    n0 = params.N0
    running_nadir = np.minimum.accumulate(tumor_array)
    relative_increase_from_nadir = (tumor_array - running_nadir) / np.maximum(running_nadir, 1e-12)

    # Check for >= 20% increase after reaching post-baseline nadir (past week 3)
    progression_indices = np.where((relative_increase_from_nadir >= 0.20) & (t_days > 21.0))[0]

    if len(progression_indices) > 0:
        prog_idx = progression_indices[0]
        progression_time_days = float(t_days[prog_idx])
        progressed = True
    else:
        progression_time_days = float(horizon_days)
        progressed = False

    progression_time_weeks = progression_time_days / 7.0

    # Best response ratio relative to baseline
    min_tumor = float(np.min(tumor_array))
    best_tumor_ratio = min_tumor / n0
    # Disease Control achieved if progression >= 10 weeks or best ratio <= 1.10
    dcr_achieved = bool(progression_time_weeks >= 10.0 or best_tumor_ratio <= 1.10)

    return VirtualPatient(
        patient_id=patient_id,
        params=params,
        schedule_name=schedule_name,
        results=traj,
        nadir_neutrophil=nadir_neutrophil,
        grade_3_4_neutropenia=grade_3_4_neutropenia,
        progression_time_days=progression_time_days,
        progression_time_weeks=progression_time_weeks,
        progressed=progressed,
        best_tumor_ratio=best_tumor_ratio,
        dcr_achieved=dcr_achieved,
    )


# =============================================================================
# 7. IN SILICO KAPLAN-MEIER SURVIVAL ESTIMATOR
# =============================================================================

def compute_kaplan_meier(
    event_times_weeks: np.ndarray,
    event_occurred: np.ndarray,
    eval_times_weeks: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Computes the non-parametric Kaplan-Meier progression-free survival (PFS) curve:
      S(t) = Prod_{t_i <= t} [1 - d_i / n_i]

    Parameters:
        event_times_weeks (np.ndarray): Array of event or censoring times in weeks.
        event_occurred (np.ndarray): Boolean array indicating if progression occurred (True) or censored (False).
        eval_times_weeks (Optional[np.ndarray]): Evaluation grid for step function.

    Returns:
        Tuple[np.ndarray, np.ndarray, float]: (time_grid, survival_probability, median_pfs_weeks).
    """
    if eval_times_weeks is None:
        eval_times_weeks = np.linspace(0.0, float(np.max(event_times_weeks)), 200)

    # Sort events by time
    order = np.argsort(event_times_weeks)
    sorted_times = event_times_weeks[order]
    sorted_events = event_occurred[order]

    unique_times = np.unique(sorted_times)
    n_total = len(event_times_weeks)

    surv_prob_at_unique = []
    current_surv = 1.0

    for t_val in unique_times:
        at_risk = np.sum(sorted_times >= t_val)
        events_at_t = np.sum((sorted_times == t_val) & (sorted_events == True))
        if at_risk > 0:
            current_surv *= (1.0 - events_at_t / at_risk)
        surv_prob_at_unique.append(current_surv)

    unique_times = np.array([0.0] + list(unique_times))
    surv_prob_at_unique = np.array([1.0] + surv_prob_at_unique)

    # Step function interpolation onto evaluation grid
    km_surv_grid = np.zeros_like(eval_times_weeks)
    for i, t_eval in enumerate(eval_times_weeks):
        valid_idx = np.where(unique_times <= t_eval)[0]
        if len(valid_idx) > 0:
            km_surv_grid[i] = surv_prob_at_unique[valid_idx[-1]]
        else:
            km_surv_grid[i] = 1.0

    # Calculate Median PFS (time where survival drops <= 0.50)
    median_idx = np.where(km_surv_grid <= 0.50)[0]
    if len(median_idx) > 0:
        median_pfs = float(eval_times_weeks[median_idx[0]])
    else:
        median_pfs = float(np.max(eval_times_weeks))  # > 50% survived horizon

    return eval_times_weeks, km_surv_grid, median_pfs


# =============================================================================
# 8. COHORT SIMULATION PIPELINE & COMPARATIVE BENCHMARKING
# =============================================================================

def run_comparative_cohort_simulation(
    n_patients: int = 100,
    horizon_weeks: int = 26,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Executes the complete forward Monte Carlo virtual cohort simulation comparing:
      1. Barbolosi Schedule (60-30-60 mg weekly)
      2. TEMPO LUNG Schedule (50-50-50 mg weekly)

    Parameters:
        n_patients (int): Cohort size (default: 100 patients).
        horizon_weeks (int): Time horizon in weeks (default: 26 weeks = 6 months = 182 days).
        seed (int): Random seed for reproducible IIV generation.

    Returns:
        Dict[str, Any]: Comprehensive simulation database with individual trajectories,
                        toxicity rates, RECIST PFS times, Kaplan-Meier curves, and summaries.
    """
    print(f"\n================================================================================", flush=True)
    print(f"STARTING FULL PK/PD COUPLED MONTE CARLO SIMULATION (N={n_patients} Patients)", flush=True)
    print(f"Time Horizon: {horizon_weeks} Weeks ({horizon_weeks*7} Days / {horizon_weeks*168} Hours)", flush=True)
    print(f"Comparing: Barbolosi (60-30-60 mg) vs TEMPO LUNG (50-50-50 mg)", flush=True)
    print(f"================================================================================\n", flush=True)

    horizon_hours = horizon_weeks * 168.0
    horizon_days = horizon_weeks * 7.0

    # Generate identical parameter sets for paired comparison
    cohort_params = generate_virtual_cohort_parameters(n_patients=n_patients, seed=seed)

    # Dosing schedules
    sched_barbolosi = generate_barbolosi_schedule(horizon_weeks=horizon_weeks)
    sched_tempo = generate_tempo_lung_schedule(horizon_weeks=horizon_weeks)

    barbolosi_patients: List[VirtualPatient] = []
    tempo_patients: List[VirtualPatient] = []

    print(f"Simulating Barbolosi (60-30-60 mg) Cohort ({n_patients} patients)...", flush=True)
    for i, p in enumerate(cohort_params):
        traj = solve_patient_trajectory(params=p, dosing_schedule=sched_barbolosi, horizon_hours=horizon_hours)
        patient_obj = evaluate_patient_endpoints(
            patient_id=i+1, params=p, schedule_name="Barbolosi (60-30-60 mg)", traj=traj, horizon_days=horizon_days
        )
        barbolosi_patients.append(patient_obj)
        if (i + 1) % 25 == 0 or (i + 1) == n_patients:
            print(f"  -> Completed {i+1}/{n_patients} Barbolosi virtual patients", flush=True)

    print(f"\nSimulating TEMPO LUNG (50-50-50 mg) Cohort ({n_patients} patients)...", flush=True)
    for i, p in enumerate(cohort_params):
        traj = solve_patient_trajectory(params=p, dosing_schedule=sched_tempo, horizon_hours=horizon_hours)
        patient_obj = evaluate_patient_endpoints(
            patient_id=i+1, params=p, schedule_name="TEMPO LUNG (50-50-50 mg)", traj=traj, horizon_days=horizon_days
        )
        tempo_patients.append(patient_obj)
        if (i + 1) % 25 == 0 or (i + 1) == n_patients:
            print(f"  -> Completed {i+1}/{n_patients} TEMPO LUNG virtual patients", flush=True)

    # -------------------------------------------------------------------------
    # Statistical Extraction & Comparisons
    # -------------------------------------------------------------------------
    # Toxicity: Grade 3/4 Neutropenia
    barb_g34_count = sum(1 for pt in barbolosi_patients if pt.grade_3_4_neutropenia)
    barb_g34_rate = (barb_g34_count / n_patients) * 100.0

    tempo_g34_count = sum(1 for pt in tempo_patients if pt.grade_3_4_neutropenia)
    tempo_g34_rate = (tempo_g34_count / n_patients) * 100.0

    # Efficacy: Disease Control Rate (DCR)
    barb_dcr_count = sum(1 for pt in barbolosi_patients if pt.dcr_achieved)
    barb_dcr_rate = (barb_dcr_count / n_patients) * 100.0

    tempo_dcr_count = sum(1 for pt in tempo_patients if pt.dcr_achieved)
    tempo_dcr_rate = (tempo_dcr_count / n_patients) * 100.0

    # Kaplan-Meier PFS Estimation
    t_grid_km = np.linspace(0.0, horizon_weeks, 200)

    barb_times = np.array([pt.progression_time_weeks for pt in barbolosi_patients])
    barb_events = np.array([pt.progressed for pt in barbolosi_patients])
    _, barb_km_surv, barb_median_pfs = compute_kaplan_meier(barb_times, barb_events, t_grid_km)

    tempo_times = np.array([pt.progression_time_weeks for pt in tempo_patients])
    tempo_events = np.array([pt.progressed for pt in tempo_patients])
    _, tempo_km_surv, tempo_median_pfs = compute_kaplan_meier(tempo_times, tempo_events, t_grid_km)

    # Print Summary Table
    print(f"\n================================================================================", flush=True)
    print(f"MONTE CARLO SIMULATION RESULTS SUMMARY (N={n_patients})", flush=True)
    print(f"================================================================================", flush=True)
    print(f"{'Clinical Metric':<35} | {'Barbolosi (60-30-60 mg)':<22} | {'TEMPO LUNG (50-50-50 mg)':<22}", flush=True)
    print(f"{'-'*35}-|-{'-'*22}-|-{'-'*22}", flush=True)
    print(f"{'Grade 3/4 Neutropenia Rate':<35} | {barb_g34_rate:>6.1f}% ({barb_g34_count}/{n_patients})          | {tempo_g34_rate:>6.1f}% ({tempo_g34_count}/{n_patients})", flush=True)
    print(f"{'Median Progression-Free Survival':<35} | {barb_median_pfs:>6.1f} weeks               | {tempo_median_pfs:>6.1f} weeks", flush=True)
    print(f"{'Disease Control Rate (DCR)':<35} | {barb_dcr_rate:>6.1f}% ({barb_dcr_count}/{n_patients})          | {tempo_dcr_rate:>6.1f}% ({tempo_dcr_count}/{n_patients})", flush=True)
    print(f"{'Median Nadir Neutrophil':<35} | {np.median([pt.nadir_neutrophil for pt in barbolosi_patients]):>6.2f} x 10^9/L            | {np.median([pt.nadir_neutrophil for pt in tempo_patients]):>6.2f} x 10^9/L", flush=True)
    print(f"================================================================================\n", flush=True)

    return {
        "n_patients": n_patients,
        "horizon_weeks": horizon_weeks,
        "t_grid_km": t_grid_km,
        "barbolosi": {
            "patients": barbolosi_patients,
            "g34_count": barb_g34_count,
            "g34_rate": barb_g34_rate,
            "dcr_count": barb_dcr_count,
            "dcr_rate": barb_dcr_rate,
            "km_surv": barb_km_surv,
            "median_pfs_weeks": barb_median_pfs,
            "times": barb_times,
            "events": barb_events,
        },
        "tempo_lung": {
            "patients": tempo_patients,
            "g34_count": tempo_g34_count,
            "g34_rate": tempo_g34_rate,
            "dcr_count": tempo_dcr_count,
            "dcr_rate": tempo_dcr_rate,
            "km_surv": tempo_km_surv,
            "median_pfs_weeks": tempo_median_pfs,
            "times": tempo_times,
            "events": tempo_events,
        }
    }


# =============================================================================
# 9. PUBLICATION-GRADE DIAGNOSTIC VISUALIZATION
# =============================================================================

def plot_full_pkpd_validation_diagnostics(
    sim_data: Dict[str, Any],
    save_path: str = "full_pkpd_coupled_diagnostics.png",
) -> None:
    """
    Generates a high-resolution 4-panel diagnostic figure visualizing:
      - Panel A: In silico Kaplan-Meier Progression-Free Survival (PFS) curves.
      - Panel B: Daily macroscopic tumor volume trajectories N(t) with RECIST progression bounds.
      - Panel C: Daily circulating neutrophil count trajectories CIRC(t) with Grade 3/4 threshold.
      - Panel D: Comparative Forest / Bar summary of clinical endpoints.
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 12), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    t_km = sim_data["t_grid_km"]
    barb = sim_data["barbolosi"]
    tempo = sim_data["tempo_lung"]
    n_pts = sim_data["n_patients"]

    c_barb = "#1f77b4"      # Deep Royal Blue
    c_tempo = "#d62728"     # Crimson Red

    # -------------------------------------------------------------------------
    # PANEL A: Kaplan-Meier Progression-Free Survival (PFS) Curves
    # -------------------------------------------------------------------------
    ax_km = axes[0, 0]
    ax_km.set_facecolor("#FAFAFA")
    ax_km.grid(True, linestyle="--", alpha=0.5, color="#CCCCCC")

    ax_km.step(t_km, barb["km_surv"] * 100.0, where="post", color=c_barb, linewidth=2.5,
               label=f"Barbolosi 60-30-60 mg (Median PFS: {barb['median_pfs_weeks']:.1f} wks)")
    ax_km.step(t_km, tempo["km_surv"] * 100.0, where="post", color=c_tempo, linewidth=2.5, linestyle="--",
               label=f"TEMPO LUNG 50-50-50 mg (Median PFS: {tempo['median_pfs_weeks']:.1f} wks)")

    # 50% Survival line
    ax_km.axhline(50.0, color="#555555", linestyle=":", linewidth=1.2, label="50% Median Survival Threshold")
    ax_km.axvline(barb['median_pfs_weeks'], color=c_barb, linestyle=":", alpha=0.7)
    ax_km.axvline(tempo['median_pfs_weeks'], color=c_tempo, linestyle=":", alpha=0.7)

    # Shaded clinical benchmark region (Barlesi trial 95% CI: 6.0 to 16.9 weeks)
    ax_km.axvspan(6.0, 16.9, color="#2ca02c", alpha=0.10, label="Barlesi Trial Benchmark 95% CI [6.0 - 16.9 wks]")

    ax_km.set_title("A. In Silico Kaplan-Meier Progression-Free Survival (PFS)", fontsize=13, fontweight="bold", pad=10)
    ax_km.set_xlabel("Time from Treatment Initiation (Weeks)", fontsize=11, fontweight="bold")
    ax_km.set_ylabel("Progression-Free Probability (%)", fontsize=11, fontweight="bold")
    ax_km.set_xlim(0.0, sim_data["horizon_weeks"])
    ax_km.set_ylim(-2.0, 105.0)
    ax_km.legend(loc="lower left", fontsize=9, framealpha=0.9)

    # -------------------------------------------------------------------------
    # PANEL B: Daily Tumor Volume Dynamics N(t)
    # -------------------------------------------------------------------------
    ax_tumor = axes[0, 1]
    ax_tumor.set_facecolor("#FAFAFA")
    ax_tumor.grid(True, linestyle="--", alpha=0.5, color="#CCCCCC")

    t_days = barb["patients"][0].results["time_days"]
    t_weeks = t_days / 7.0

    # Plot sample individual trajectories
    for pt in barb["patients"][:25]:
        ax_tumor.plot(t_weeks, pt.results["tumor_volume_N"], color=c_barb, alpha=0.15, linewidth=0.8)
    for pt in tempo["patients"][:25]:
        ax_tumor.plot(t_weeks, pt.results["tumor_volume_N"], color=c_tempo, alpha=0.15, linewidth=0.8, linestyle="--")

    # Cohort medians
    barb_med_tumor = np.median([pt.results["tumor_volume_N"] for pt in barb["patients"]], axis=0)
    tempo_med_tumor = np.median([pt.results["tumor_volume_N"] for pt in tempo["patients"]], axis=0)

    ax_tumor.plot(t_weeks, barb_med_tumor, color=c_barb, linewidth=3.0, label="Barbolosi Cohort Median N(t)")
    ax_tumor.plot(t_weeks, tempo_med_tumor, color=c_tempo, linewidth=3.0, linestyle="--", label="TEMPO LUNG Cohort Median N(t)")

    # Carrying capacity ceiling
    ax_tumor.axhline(2000.0, color="#8B0000", linestyle="-.", linewidth=1.5, label="Carrying Capacity Ceiling (K=2000 mm³)")

    ax_tumor.set_title("B. Daily Macroscopic Tumor Burden Dynamics N(t)", fontsize=13, fontweight="bold", pad=10)
    ax_tumor.set_xlabel("Time (Weeks)", fontsize=11, fontweight="bold")
    ax_tumor.set_ylabel("Tumor Volume (mm³)", fontsize=11, fontweight="bold")
    ax_tumor.set_xlim(0.0, sim_data["horizon_weeks"])
    ax_tumor.set_yscale("log")
    ax_tumor.legend(loc="upper left", fontsize=9, framealpha=0.9)

    # -------------------------------------------------------------------------
    # PANEL C: Daily Circulating Neutrophils CIRC(t) & CTCAE Toxicity
    # -------------------------------------------------------------------------
    ax_tox = axes[1, 0]
    ax_tox.set_facecolor("#FAFAFA")
    ax_tox.grid(True, linestyle="--", alpha=0.5, color="#CCCCCC")

    # Plot individual trajectories
    for pt in barb["patients"][:25]:
        ax_tox.plot(t_weeks, pt.results["CIRC"], color=c_barb, alpha=0.15, linewidth=0.8)

    # Cohort medians
    barb_med_circ = np.median([pt.results["CIRC"] for pt in barb["patients"]], axis=0)
    tempo_med_circ = np.median([pt.results["CIRC"] for pt in tempo["patients"]], axis=0)

    ax_tox.plot(t_weeks, barb_med_circ, color=c_barb, linewidth=2.8, label="Barbolosi Cohort Median Neutrophils")
    ax_tox.plot(t_weeks, tempo_med_circ, color=c_tempo, linewidth=2.8, linestyle="--", label="TEMPO LUNG Cohort Median Neutrophils")

    # CTCAE Grade Cutoffs
    ax_tox.axhline(1.0, color="#D9534F", linestyle="--", linewidth=1.8, label="Grade 3/4 Neutropenia Threshold (< 1.0 x 10⁹/L)")
    ax_tox.axhline(0.5, color="#7F0000", linestyle=":", linewidth=1.5, label="Grade 4 Life-Threatening Cutoff (< 0.5 x 10⁹/L)")
    ax_tox.axhline(5.05, color="#2CA02C", linestyle=":", linewidth=1.2, label="Physiological Baseline (Circ0 = 5.05 x 10⁹/L)")

    ax_tox.set_title("C. Daily Circulating Neutrophil Dynamics & Toxicity Grading", fontsize=13, fontweight="bold", pad=10)
    ax_tox.set_xlabel("Time (Weeks)", fontsize=11, fontweight="bold")
    ax_tox.set_ylabel("Circulating Neutrophils (10⁹ cells/L)", fontsize=11, fontweight="bold")
    ax_tox.set_xlim(0.0, min(12.0, sim_data["horizon_weeks"]))  # Zoom into first 12 weeks
    ax_tox.set_ylim(0.0, 7.5)
    ax_tox.legend(loc="lower right", fontsize=9, framealpha=0.9)

    # -------------------------------------------------------------------------
    # PANEL D: Comparative Bar Summary of Clinical Endpoints
    # -------------------------------------------------------------------------
    ax_bar = axes[1, 1]
    ax_bar.set_facecolor("#FAFAFA")
    ax_bar.grid(True, linestyle="--", alpha=0.5, color="#CCCCCC", axis="y")

    metrics = ["Grade 3/4 Neutropenia (%)", "Disease Control Rate (%)", "Median PFS (Weeks)"]
    barb_values = [barb["g34_rate"], barb["dcr_rate"], barb["median_pfs_weeks"]]
    tempo_values = [tempo["g34_rate"], tempo["dcr_rate"], tempo["median_pfs_weeks"]]

    x = np.arange(len(metrics))
    width = 0.35

    rects1 = ax_bar.bar(x - width/2, barb_values, width, label="Barbolosi (60-30-60 mg)", color=c_barb, edgecolor="#003366")
    rects2 = ax_bar.bar(x + width/2, tempo_values, width, label="TEMPO LUNG (50-50-50 mg)", color=c_tempo, edgecolor="#660000")

    # Add direct value labels on top of bars
    for rect in rects1:
        h = rect.get_height()
        ax_bar.annotate(f"{h:.1f}", xy=(rect.get_x() + rect.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                        fontsize=10, fontweight="bold", color=c_barb)
    for rect in rects2:
        h = rect.get_height()
        ax_bar.annotate(f"{h:.1f}", xy=(rect.get_x() + rect.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                        fontsize=10, fontweight="bold", color=c_tempo)

    ax_bar.set_title("D. Comparative Clinical Efficacy & Safety Endpoints", fontsize=13, fontweight="bold", pad=10)
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(metrics, fontsize=10, fontweight="bold")
    ax_bar.set_ylabel("Clinical Metric Value", fontsize=11, fontweight="bold")
    ax_bar.set_ylim(0, max(max(barb_values), max(tempo_values)) * 1.25)
    ax_bar.legend(loc="upper right", fontsize=9, framealpha=0.9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Publication diagnostic figure saved successfully to: {save_path}", flush=True)


# =============================================================================
# 10. MAIN EXECUTION PIPELINE
# =============================================================================

def main():
    """
    Main execution pipeline:
      1. Instantiates the unified coupled PK/PD mathematical architecture.
      2. Performs forward Monte Carlo simulations of N=100 virtual patients.
      3. Simulates Barbolosi (60-30-60 mg) vs TEMPO LUNG (50-50-50 mg) schedules.
      4. Extracts RECIST 1.1 progression endpoints and Grade 3/4 neutropenia rates.
      5. Generates Kaplan-Meier progression-free survival (PFS) curves and diagnostic plots.
    """
    print("\n" + "="*80, flush=True)
    print("UNIFIED FULL PK/PD COUPLED MODEL EXECUTION (full_pk_pd_model_actual.py)", flush=True)
    print("="*80, flush=True)

    # Run cohort simulation over 6-month horizon (26 weeks) with N=100 patients
    sim_data = run_comparative_cohort_simulation(
        n_patients=100,
        horizon_weeks=26,
        seed=42,
    )

    # Generate publication diagnostics
    output_png_path = "full_pkpd_coupled_diagnostics.png"
    plot_full_pkpd_validation_diagnostics(sim_data=sim_data, save_path=output_png_path)

    print("\nSimulation and validation completed successfully.", flush=True)


if __name__ == "__main__":
    main()
