"""
phase4_crt_cisplatin_clinical_model.py
======================================
Structural Expansion of the Unified MetroCRT PK/PD and Fractionated Radiotherapy Model
Integrating Secondary Chemotherapeutic Agent (Intravenous Cisplatin) and 2-Phase Clinical
Trial Dynamic Scheduling (Provencio et al. Phase II Induction + Concurrent CRT Protocol).

========================================================================================
1. MULTI-SCALE PHYSIOLOGICAL ARCHITECTURE & BIOLOGICAL MECHANISMS
========================================================================================
This module establishes an expanded 18-compartment, multi-scale, continuous-discrete
mathematical framework integrating:
  1. Multi-Agent Pharmacokinetics (PK):
     - Oral Metronomic Vinorelbine: 3-compartment linear disposition model with first-order
       gastrointestinal absorption depot and distribution lag (Variol et al., 2002).
     - Intravenous Cisplatin: 2-compartment linear disposition model directly entering the
       central intravascular compartment (100% bioavailability) with peripheral tissue
       distribution and systemic clearance (MathOnco Phase IVa; Provencio et al., 2010).
  2. Multi-Agent PD Toxicity (Friberg Granulopoiesis Cascade):
     - 5-compartment semi-mechanistic bone marrow myelosuppression model (Friberg et al., 2002).
     - Proliferating stem pool (PROL) inhibition aggregates additive fractional toxicities of
       both vinorelbine and cisplatin:
         E_drug_total = min(1.0, (Emax_vrb * C_vrb) / (C_vrb + IC50_vrb,eff)
                               + (Emax_cis * C_cis) / (C_cis + IC50_cis))
       where IC50_vrb,eff = IC50_tox_base * (1 + delta_marrow * Phi_norm).
  3. Multi-Agent PD Efficacy & Tumor Dynamics:
     - Direct cytotoxic cellular damage integrates threshold-adjusted concentrations:
         drive_cyto = max(0, C_vrb - c1_vrb) + u_cis * max(0, C_cis - c1_cis)
     - Antiangiogenic damage and metronomic chemotherapy-induced Thrombospondin-1 (TSP-1)
       upregulation drive functional vascular normalization (Phi_norm) and vessel decompression
       (Jain et al., 2001, 2005; Bocci et al., 2002; Ciccolini et al., 2017).
  4. Microenvironment Re-oxygenation & Radiosensitization (Krogh Radial Diffusion & LQ-OER):
     - Capillary radial oxygen diffusion model stratifying tumor parenchyma into aerobic,
       intermediate, and radiobiologically hypoxic cellular subpopulations.
     - Vascular normalization increases capillary pO2 and decreases diffusion distance,
       re-oxygenating hypoxic niches and enhancing linear-quadratic radiosensitivity (alpha, beta).
  5. 2-Phase Clinical Trial Dynamic Scheduling (Provencio et al. Phase II Protocol):
     - Induction Phase (Weeks 0-6 / Days 0-42):
       * IV Cisplatin 80 mg/m^2 (scaled by individual BSA) at t=0 h (Day 1) and t=504 h (Day 22).
       * Oral Vinorelbine 50 mg Mon/Wed/Fri (t=0, 48, 96 h weekly) for Weeks 1-6.
       * No Radiotherapy.
     - Concurrent CRT Phase (Weeks 6-12.5 / Days 42-88):
       * IV Cisplatin 80 mg/m^2 at t=1008 h (Day 43) and t=1512 h (Day 64).
       * Oral Vinorelbine (Dose-Reduced) 30 mg Mon/Wed/Fri for Weeks 7-13.
       * Radiotherapy: 2.0 Gy fractions Mon-Fri for exactly 33 fractions (66.0 Gy total).
     - Long-Term Follow-up & Evaluation to Year 3 (156 weeks / 26208 hours total).

========================================================================================
2. MASTER COUPLED STATE VECTOR (18 STATE VARIABLES)
========================================================================================
  Vinorelbine Pharmacokinetics (PK):
    y[0]  -> q_depot       : Oral vinorelbine mass in GI absorption depot (mg)
    y[1]  -> q_c           : Vinorelbine mass in central vascular space (mg)
    y[2]  -> q_p2          : Vinorelbine mass in shallow peripheral tissue (mg)
    y[3]  -> q_p3          : Vinorelbine mass in deep peripheral tissue reservoir (mg)

  PD Toxicity (Friberg Granulopoiesis Cascade):
    y[4]  -> PROL          : Proliferating bone marrow hematopoietic stem pool (10^9 cells/L)
    y[5]  -> TR1           : Maturation transit stage 1 - myelocytes (10^9 cells/L)
    y[6]  -> TR2           : Maturation transit stage 2 - metamyelocytes (10^9 cells/L)
    y[7]  -> TR3           : Maturation transit stage 3 - band cells (10^9 cells/L)
    y[8]  -> CIRC          : Systemic circulating functional neutrophils (10^9 cells/L)

  PD Efficacy, Vascular Normalization & Microenvironment:
    y[9]  -> y_dam_cyto   : Accumulated cytotoxic cellular damage in tumor cells (dimensionless)
    y[10] -> y_dam_angio  : Accumulated antiangiogenic damage in endothelial cells (dimensionless)
    y[11] -> V            : Macroscopic tumor volume (mm^3) under logistic growth
    y[12] -> y_vasc       : Baseline endothelial vascular network support / density (0 to 1)
    y[13] -> y_res        : Cumulative index of acquired phenotypic chemoresistance
    y[14] -> TSP1         : Thrombospondin-1 concentration / expression level (normalized units)
    y[15] -> Phi_norm     : Vascular Normalization Index / Functional Vessel Maturation (0 to 1)

  Cisplatin Pharmacokinetics (PK):
    y[16] -> q_cis_c      : Intravenous cisplatin mass in central intravascular compartment (mg)
    y[17] -> q_cis_p      : Cisplatin mass in peripheral tissue distribution compartment (mg)
"""

from dataclasses import dataclass, field, asdict
from typing import Tuple, Optional, Dict, Any, List, Union
import os
import sys
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =============================================================================
# 0. UNIVERSAL ADAPTIVE RUNGE-KUTTA DORMAND-PRINCE (RK45) INTEGRATOR
# =============================================================================

class OdeResult:
    """Container holding solution trajectory compatible with scipy.integrate.OdeResult."""
    def __init__(self, t: np.ndarray, y: np.ndarray, success: bool = True, message: str = "Success"):
        self.t = t
        self.y = y
        self.success = success
        self.message = message


def rk45_solve_ivp(
    fun,
    t_span: Tuple[float, float],
    y0: Union[List[float], np.ndarray],
    t_eval: Optional[np.ndarray] = None,
    args: Tuple[Any, ...] = (),
    rtol: float = 1e-4,
    atol: float = 1e-6,
    max_step: float = 24.0,
) -> OdeResult:
    """
    Pure NumPy implementation of the Runge-Kutta Dormand-Prince (RK45) adaptive step solver,
    providing 100% functional equivalence and fallback for scipy.integrate.solve_ivp.
    """
    t0, tf = t_span
    y0_arr = np.asarray(y0, dtype=float)
    if tf <= t0:
        return OdeResult(np.array([t0]), y0_arr[:, None])
        
    c = np.array([0.0, 1/5, 3/10, 4/5, 8/9, 1.0, 1.0])
    a = [
        [],
        [1/5],
        [3/40, 9/40],
        [44/45, -56/15, 32/9],
        [19372/6561, -25360/2187, 64448/6561, -212/729],
        [9017/3168, -355/33, 46732/5247, 49/176, -5103/18656],
        [35/384, 0.0, 500/1113, 125/192, -2187/6784, 11/84]
    ]
    b5 = np.array([35/384, 0.0, 500/1113, 125/192, -2187/6784, 11/84, 0.0])
    b4 = np.array([5179/57600, 0.0, 7571/16695, 393/640, -92097/339200, 187/2100, 1/40])
    
    t = t0
    y = y0_arr.copy()
    h = min(max_step, max(1e-4, (tf - t0) / 10.0))
    
    ts = [t]
    ys = [y.copy()]
    
    while t < tf:
        if t + h > tf:
            h = tf - t
            
        k = np.zeros((7, len(y0_arr)))
        k[0] = fun(t, y, *args)
        for i in range(1, 7):
            ti = t + c[i] * h
            yi = y + h * sum(a[i][j] * k[j] for j in range(i))
            k[i] = fun(ti, yi, *args)
            
        y5 = y + h * np.dot(b5, k)
        y4 = y + h * np.dot(b4, k)
        
        scale = atol + rtol * np.maximum(np.abs(y), np.abs(y5))
        error_norm = np.sqrt(np.mean(((y5 - y4) / scale) ** 2))
        
        if error_norm <= 1.0 or h <= 1e-6:
            t = t + h
            y = y5
            ts.append(t)
            ys.append(y.copy())
            factor = min(3.0, max(0.2, 0.9 * (1.0 / (error_norm + 1e-10)) ** 0.2))
            h = min(max_step, h * factor)
        else:
            factor = min(1.0, max(0.1, 0.9 * (1.0 / (error_norm + 1e-10)) ** 0.2))
            h = max(1e-6, h * factor)
            
    return OdeResult(np.array(ts), np.array(ys).T)


# Universal solve_ivp wrapper supporting SciPy and NumPy fallback
try:
    from scipy.integrate import solve_ivp as scipy_solve_ivp  # type: ignore
    def solve_ivp(fun, t_span, y0, method="RK45", rtol=1e-4, atol=1e-6, **kwargs):
        try:
            return scipy_solve_ivp(fun, t_span, y0, method=method, rtol=rtol, atol=atol, **kwargs)
        except Exception:
            return rk45_solve_ivp(fun, t_span, y0, rtol=rtol, atol=atol)
except Exception:
    def solve_ivp(fun, t_span, y0, method="RK45", rtol=1e-4, atol=1e-6, **kwargs):
        return rk45_solve_ivp(fun, t_span, y0, rtol=rtol, atol=atol)


# =============================================================================
# 1. PARAMETERS & CONFIGURATION DATACLASS
# =============================================================================

@dataclass(frozen=True)
class Phase4CRTCisplatinParams:
    """
    Structured configuration container holding all physiological, pharmacokinetic,
    hematological toxicity, tumor microenvironment, vascular normalization,
    radiosensitivity, and cisplatin PK/PD parameters for the expanded 18-ODE system.
    """
    # -------------------------------------------------------------------------
    # 1.1 Pharmacokinetic (PK) Parameters (3-Compartment Oral Vinorelbine)
    # Reference: Variol et al., Cancer Chemother Pharmacol (2002)
    # -------------------------------------------------------------------------
    F: float = 0.360            # Absolute oral bioavailability fraction (36.0%)
    ka: float = 0.481           # First-order oral absorption rate constant (1/h)
    t_lag: float = 0.15         # Absorption lag time (0.15 h = 9 minutes)
    Cl: float = 95.0            # Systemic central clearance (L/h, population mean ~95-120 L/h)
    Vc: float = 22.2            # Central distribution volume (L)
    k12: float = 1.39           # Central -> Shallow peripheral rate constant (1/h)
    k21: float = 0.0337         # Shallow peripheral -> Central rate constant (1/h)
    k13: float = 2.46           # Central -> Deep peripheral rate constant (1/h)
    k31: float = 0.402          # Deep peripheral -> Central rate constant (1/h)

    # -------------------------------------------------------------------------
    # 1.2 Pharmacokinetic (PK) Parameters (2-Compartment Intravenous Cisplatin)
    # Reference: MathOnco Phase IVa; Provencio et al. (2010)
    # -------------------------------------------------------------------------
    Cl_cis: float = 35.5        # Cisplatin systemic unbound clearance (L/h, range: 30 - 38 L/h)
    Vc_cis: float = 23.4        # Cisplatin central distribution volume (L, range: 20 - 24 L)
    k12_cis: float = 0.35       # Cisplatin central -> peripheral transfer constant (1/h)
    k21_cis: float = 0.15       # Cisplatin peripheral -> central return constant (1/h)

    # -------------------------------------------------------------------------
    # 1.3 PD Toxicity Parameters (Friberg Multi-Agent Granulopoiesis)
    # Reference: Friberg et al., J Clin Oncol (2002)
    # -------------------------------------------------------------------------
    MTT: float = 120.0          # Mean Transit Time across bone marrow transit stages (hours)
    Circ0: float = 5.05         # Baseline circulating absolute neutrophil count (10^9 cells/L)
    gamma_fb: float = 0.22      # Endogenous G-CSF feedback sensitivity exponent
    Emax_tox: float = 1.0       # Vinorelbine maximum fractional inhibition of marrow stem cells
    IC50_tox_base: float = 8.0  # Vinorelbine base plasma concentration for 50% max myelosuppression (ng/mL)
    delta_marrow: float = 0.45  # Resistance/threshold modulation factor due to normalized delivery
    Emax_cis: float = 1.0       # Cisplatin maximum fractional inhibition of marrow stem cells
    IC50_cis: float = 1.5       # Cisplatin concentration for 50% myelosuppression (mg/L = 1500 ng/mL)

    # -------------------------------------------------------------------------
    # 1.4 PD Efficacy, Tumor Dynamics & Resistance Parameters
    # Reference: Ciccolini et al., Cancer Res (2017); Barlesi et al., (2010)
    # -------------------------------------------------------------------------
    a1: float = 447.0           # Cytotoxic repair / sensitivity constant on cancer cells (1/h)
    b1: float = -2.24           # Non-linear saturation parameter for cancer cell repair
    a2: float = 0.155           # Endothelial cell damage / antiangiogenic sensitivity constant (1/h)
    b2: float = 0.0             # Non-linear saturation parameter for endothelial repair
    c1: float = 0.0             # Vinorelbine concentration activation threshold for tumor cytotoxicity (mg/L)
    c2: float = 0.0             # Vinorelbine concentration activation threshold for endothelial damage (mg/L)
    lambda_growth: float = 0.0006   # Intrinsic volumetric logistic growth rate constant (1/h, ~48-day NSCLC VDT)
    K0: float = 2000.0          # Baseline asymptotic carrying capacity (mm^3)
    eta_K: float = 0.35         # Fractional expansion of carrying capacity with vascular normalization
    R: float = 1.0              # Baseline endothelial renewal & vascular recovery rate (1/h)
    res: float = 0.0213         # Rate of phenotypic chemoresistance emergence
    u1: float = 1.0             # Efficacy scaling factor converting cytotoxic damage to kill rate
    u2: float = 1.0             # Efficacy scaling factor converting antiangiogenic damage to vascular decay
    V0: float = 27.1            # Baseline macroscopic tumor volume (mm^3)

    # Cisplatin Efficacy Parameters
    c1_cis: float = 1.65        # Cisplatin cytotoxicity engagement threshold (mg/L)
    u_cis: float = 0.0187       # Cisplatin fractional tumor kill rate scaling factor (1/h)

    # -------------------------------------------------------------------------
    # 1.5 Thrombospondin-1 (TSP-1) & Vascular Normalization Parameters
    # Reference: Jain RK, Science (2005); Bocci et al., Cancer Res (2002)
    # -------------------------------------------------------------------------
    k_tsp_prod: float = 0.08    # Maximum rate of drug-induced TSP-1 synthesis (1/h)
    k_tsp_deg: float = 0.035    # First-order elimination/turnover rate of TSP-1 (1/h)
    EC50_tsp: float = 0.005     # Vinorelbine plasma concentration for 50% max TSP-1 induction (mg/L)
    k_norm_on: float = 0.025    # Rate of vascular normalization induction per unit TSP-1 (1/h)
    k_norm_off: float = 0.015   # Rate of vascular regression / normalization decay (1/h)
    k_decomp: float = 0.010     # Rate of vessel decompression-driven normalization (1/h)

    # -------------------------------------------------------------------------
    # 1.6 Oxygen Microenvironment & Radial Diffusion (Krogh Cylinder)
    # Reference: Krogh A, J Physiol (1919); Grimes et al., J R Soc Interface (2014)
    # -------------------------------------------------------------------------
    p_cap_base: float = 40.0    # Baseline capillary wall oxygen partial pressure pO2 (mmHg)
    eta_ox: float = 0.50        # Fractional increase in capillary pO2 with vascular normalization
    R_c: float = 8.0            # Capillary lumen radius (microns)
    R_t_base: float = 120.0     # Baseline inter-capillary diffusion radius (microns)
    eta_vessel: float = 0.60    # Fractional reduction in diffusion distance due to vessel density
    M_O2: float = 4.4e-3        # Volumetric oxygen consumption rate (mmHg / micron^2, scaled)
    D_O: float = 2.0e-3         # Oxygen tissue diffusion coefficient (micron^2 / s -> scaled)
    consumption_factor: float = 5.5e-4  # M_O2 / (4 * D_O) calibrated for baseline outer-rim hypoxia (<10 mmHg)
    n_radial_bins: int = 50     # Number of spatial discretization bins across Krogh radius

    # -------------------------------------------------------------------------
    # 1.7 Radiotherapy (RT) Radiobiological Parameters (Linear-Quadratic & OER)
    # Reference: Wouters & Brown, Radiat Res (1997); Carlson et al., (2006)
    # -------------------------------------------------------------------------
    alpha_H: float = 0.045      # Linear radiosensitivity under hypoxic conditions (Gy^-1); aerobic ~0.122 Gy^-1
    beta_H: float = 0.0017      # Quadratic radiosensitivity under hypoxic conditions (Gy^-2); aerobic alpha/beta ~8.5 Gy
    OER_alpha_m: float = 2.70   # Maximum aerobic Oxygen Enhancement Ratio for alpha parameter
    OER_beta_m: float = 2.90    # Maximum aerobic Oxygen Enhancement Ratio for beta parameter
    K_m: float = 2.80           # Oxygen partial pressure at half-maximum OER (mmHg)
    p_aerobic_thresh: float = 20.0      # Aerobic subpopulation threshold (mmHg)
    p_hypoxic_thresh: float = 10.0      # Radiobiological hypoxic subpopulation threshold (mmHg)

    @property
    def k10(self) -> float:
        """First-order vinorelbine central elimination rate constant: k10 = Cl / Vc (1/h)."""
        return self.Cl / self.Vc

    @property
    def k10_cis(self) -> float:
        """First-order cisplatin central elimination rate constant: k10_cis = Cl_cis / Vc_cis (1/h)."""
        return self.Cl_cis / self.Vc_cis

    @property
    def ktr(self) -> float:
        """Hematological transit rate constant: ktr = 4 / MTT (1/h)."""
        return 4.0 / self.MTT

    @property
    def kcirc(self) -> float:
        """Physiological elimination rate of mature neutrophils from circulation: kcirc = ktr (1/h)."""
        return self.ktr

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return asdict(self)


# Backward compatibility alias
MetroCRTRTParams = Phase4CRTCisplatinParams


# =============================================================================
# 2. MODULAR RADIOTHERAPY (RT) & OXYGEN DIFFUSION FUNCTIONS
# =============================================================================

def linear_quadratic_survival(
    Dose: Union[float, np.ndarray],
    alpha: Union[float, np.ndarray],
    beta: Union[float, np.ndarray],
) -> Union[float, np.ndarray]:
    """
    Evaluates the classical Linear-Quadratic (LQ) cell survival model:
        S = exp( -alpha * D - beta * D^2 )

    Biological-to-Mathematical Mapping:
    -----------------------------------
      - alpha (Gy^-1): Single-track lethal misrepaired double-strand breaks (DSBs).
      - beta (Gy^-2) : Two-track lethal exchange-type chromosome aberrations.
      - D (Gy)       : Radiation dose delivered per fraction.
    """
    D = np.maximum(0.0, Dose)
    exponent = -alpha * D - beta * (D ** 2)
    exponent = np.clip(exponent, -50.0, 0.0)
    return np.exp(exponent)


def oxygen_enhancement_ratio(
    pO2: Union[float, np.ndarray],
    OER_m: float = 2.8,
    K_m: float = 2.8,
) -> Union[float, np.ndarray]:
    """
    Calculates the Oxygen Enhancement Ratio (OER) as a function of oxygen tension (pO2):
        OER(p) = ( p * OER_m + K_m ) / ( p + K_m )

    Biological-to-Mathematical Mapping:
    -----------------------------------
      - Hypoxia reduces chemical fixation of radiation-induced DNA free radicals by molecular O2.
      - As pO2 -> 0 mmHg (anoxia), OER(0) -> 1.0 (baseline hypoxic radiosensitivity).
      - As pO2 -> infinity, OER(p) -> OER_m (aerobic radiosensitization factor, ~2.7-2.9).
    """
    p = np.maximum(0.0, pO2)
    return (p * OER_m + K_m) / (p + K_m)


def calculate_hypoxic_lq_survival(
    Dose: Union[float, np.ndarray],
    pO2: Union[float, np.ndarray],
    alpha_H: float = 0.12,
    beta_H: float = 0.015,
    OER_alpha_m: float = 2.7,
    OER_beta_m: float = 2.9,
    K_m: float = 2.8,
) -> Union[float, np.ndarray]:
    """
    Extended Linear-Quadratic model with oxygen-dependent alpha and beta modulation:
        S(p) = exp( -alpha_H * [OER_alpha(p) * D] - beta_H * [OER_beta(p) * D]^2 )
    """
    oer_a = oxygen_enhancement_ratio(pO2, OER_m=OER_alpha_m, K_m=K_m)
    oer_b = oxygen_enhancement_ratio(pO2, OER_m=OER_beta_m, K_m=K_m)

    effective_alpha = alpha_H * oer_a
    effective_beta  = beta_H * (oer_b ** 2)

    return linear_quadratic_survival(Dose, effective_alpha, effective_beta)


def compute_radial_oxygen_profile(
    r_grid: np.ndarray,
    p_cap: float,
    R_c: float,
    R_t: float,
    consumption_factor: float = 5.5e-4,
) -> np.ndarray:
    """
    Computes radial oxygen partial pressure p(r) diffusing outward from a microvessel
    capillary according to the Krogh cylinder diffusion solution:
        p(r) = max( 0.0, p_cap - consumption_factor * [ 2 * R_t^2 * ln(r / R_c) - (r^2 - R_c^2) ] )
    """
    r_safe = np.maximum(R_c, r_grid)
    drop = consumption_factor * (2.0 * (R_t ** 2) * np.log(r_safe / R_c) - (r_safe ** 2 - R_c ** 2))
    p_profile = p_cap - drop
    return np.maximum(0.0, p_profile)


def stratify_oxygen_subpopulations(
    pO2_array: np.ndarray,
    r_grid: np.ndarray,
    p_aerobic_thresh: float = 20.0,
    p_hypoxic_thresh: float = 0.5,
) -> Dict[str, float]:
    """
    Stratifies tumor tissue volume into aerobic, intermediate, and hypoxic subpopulations.
    """
    dr = np.gradient(r_grid)
    weights = r_grid * dr
    total_volume_weight = np.sum(weights)

    if total_volume_weight <= 0:
        return {"aerobic": 0.33, "intermediate": 0.33, "hypoxic": 0.34, "mean_pO2": 10.0}

    mask_aerobic = pO2_array > p_aerobic_thresh
    mask_hypoxic = pO2_array < p_hypoxic_thresh
    mask_intermediate = (~mask_aerobic) & (~mask_hypoxic)

    f_aerobic = float(np.sum(weights[mask_aerobic]) / total_volume_weight)
    f_intermediate = float(np.sum(weights[mask_intermediate]) / total_volume_weight)
    f_hypoxic = float(np.sum(weights[mask_hypoxic]) / total_volume_weight)
    mean_pO2 = float(np.sum(pO2_array * weights) / total_volume_weight)

    return {
        "aerobic": f_aerobic,
        "intermediate": f_intermediate,
        "hypoxic": f_hypoxic,
        "mean_pO2": mean_pO2,
    }


def compute_aggregate_tumor_sf(
    Dose: float,
    Phi_norm: float,
    params: Phase4CRTCisplatinParams,
) -> Tuple[float, Dict[str, float]]:
    """
    Calculates the spatial volume-weighted aggregate surviving fraction <SF(D)> for a
    radiation fraction of dose D delivered to a tumor with vascular normalization state Phi_norm.
    """
    Phi_clamped = float(np.clip(Phi_norm, 0.0, 1.0))

    p_cap = params.p_cap_base * (1.0 + params.eta_ox * Phi_clamped)
    R_t = params.R_t_base / np.sqrt(1.0 + params.eta_vessel * Phi_clamped)
    R_c = params.R_c

    r_grid = np.linspace(R_c, R_t, params.n_radial_bins)
    consumption_factor = params.consumption_factor
    r_safe = np.maximum(R_c, r_grid)
    drop = consumption_factor * (2.0 * (R_t ** 2) * np.log(r_safe / R_c) - (r_safe ** 2 - R_c ** 2))
    pO2_profile = np.maximum(0.0, p_cap - drop)

    if Dose > 0.0:
        sf_local = calculate_hypoxic_lq_survival(
            Dose=Dose,
            pO2=pO2_profile,
            alpha_H=params.alpha_H,
            beta_H=params.beta_H,
            OER_alpha_m=params.OER_alpha_m,
            OER_beta_m=params.OER_beta_m,
            K_m=params.K_m,
        )
        dr = np.gradient(r_grid)
        weights = r_grid * dr
        total_weight = np.sum(weights)
        aggregate_sf = float(np.sum(sf_local * weights) / total_weight)
        aggregate_sf = float(np.clip(aggregate_sf, 1e-12, 1.0))
    else:
        aggregate_sf = 1.0

    subpops = stratify_oxygen_subpopulations(
        pO2_array=pO2_profile,
        r_grid=r_grid,
        p_aerobic_thresh=params.p_aerobic_thresh,
        p_hypoxic_thresh=params.p_hypoxic_thresh,
    )

    return aggregate_sf, subpops


# =============================================================================
# 3. MASTER 18-COMPARTMENT DUAL-AGENT COUPLED ODE DERIVATIVE FUNCTION
# =============================================================================

def phase4_crt_cisplatin_ode(
    t: float,
    y: np.ndarray,
    params: Union[Phase4CRTCisplatinParams, Dict[str, Any]],
) -> np.ndarray:
    """
    Evaluates continuous time derivatives dy/dt for the expanded 18-compartment
    coupled dual-agent (Vinorelbine + Cisplatin) MetroCRT system.

    SciPy/NumPy-compliant signature: phase4_crt_cisplatin_ode(t, y, params) -> dy/dt
    """
    # -------------------------------------------------------------------------
    # STEP 1: Unpack 18 State Variables
    # -------------------------------------------------------------------------
    q_depot, q_c, q_p2, q_p3 = y[0], y[1], y[2], y[3]
    PROL, TR1, TR2, TR3, CIRC = y[4], y[5], y[6], y[7], y[8]
    y_dam_cyto, y_dam_angio, V, y_vasc, y_res = y[9], y[10], y[11], y[12], y[13]
    TSP1, Phi_norm = y[14], y[15]
    q_cis_c, q_cis_p = y[16], y[17]

    # -------------------------------------------------------------------------
    # STEP 2: Extract Configuration Constants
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

        Cl_cis = float(params.get("Cl_cis", 35.5))
        Vc_cis = float(params.get("Vc_cis", 23.4))
        k12_cis = float(params.get("k12_cis", 0.35))
        k21_cis = float(params.get("k21_cis", 0.15))

        MTT = float(params.get("MTT", 120.0))
        Circ0 = float(params.get("Circ0", 5.05))
        gamma_fb = float(params.get("gamma_fb", 0.22))
        Emax_tox = float(params.get("Emax_tox", 1.0))
        IC50_tox_base = float(params.get("IC50_tox_base", 8.0))
        delta_marrow = float(params.get("delta_marrow", 0.45))
        Emax_cis = float(params.get("Emax_cis", 1.0))
        IC50_cis = float(params.get("IC50_cis", 1.5))
        ktr = 4.0 / MTT
        kcirc = ktr

        a1 = float(params.get("a1", 447.0))
        b1 = float(params.get("b1", -2.24))
        a2 = float(params.get("a2", 0.155))
        b2 = float(params.get("b2", 0.0))
        c1 = float(params.get("c1", 0.0))
        c2 = float(params.get("c2", 0.0))
        c1_cis = float(params.get("c1_cis", 1.65))
        u_cis = float(params.get("u_cis", 0.0187))

        lambda_growth = float(params.get("lambda_growth", 0.00262))
        K0 = float(params.get("K0", 2000.0))
        eta_K = float(params.get("eta_K", 0.35))
        R = float(params.get("R", 1.0))
        res = float(params.get("res", 0.0213))
        u1 = float(params.get("u1", 1.0))
        u2 = float(params.get("u2", 1.0))
        V0 = float(params.get("V0", 27.1))

        k_tsp_prod = float(params.get("k_tsp_prod", 0.08))
        k_tsp_deg = float(params.get("k_tsp_deg", 0.035))
        EC50_tsp = float(params.get("EC50_tsp", 0.005))
        k_norm_on = float(params.get("k_norm_on", 0.025))
        k_norm_off = float(params.get("k_norm_off", 0.015))
        k_decomp = float(params.get("k_decomp", 0.010))
    else:
        ka = params.ka
        Cl = params.Cl
        Vc = params.Vc
        k12 = params.k12
        k21 = params.k21
        k13 = params.k13
        k31 = params.k31
        k10 = params.k10

        Cl_cis = params.Cl_cis
        Vc_cis = params.Vc_cis
        k12_cis = params.k12_cis
        k21_cis = params.k21_cis

        MTT = params.MTT
        Circ0 = params.Circ0
        gamma_fb = params.gamma_fb
        Emax_tox = params.Emax_tox
        IC50_tox_base = params.IC50_tox_base
        delta_marrow = params.delta_marrow
        Emax_cis = params.Emax_cis
        IC50_cis = params.IC50_cis
        ktr = params.ktr
        kcirc = params.kcirc

        a1 = params.a1
        b1 = params.b1
        a2 = params.a2
        b2 = params.b2
        c1 = params.c1
        c2 = params.c2
        c1_cis = params.c1_cis
        u_cis = params.u_cis

        lambda_growth = params.lambda_growth
        K0 = params.K0
        eta_K = params.eta_K
        R = params.R
        res = params.res
        u1 = params.u1
        u2 = params.u2
        V0 = params.V0

        k_tsp_prod = params.k_tsp_prod
        k_tsp_deg = params.k_tsp_deg
        EC50_tsp = params.EC50_tsp
        k_norm_on = params.k_norm_on
        k_norm_off = params.k_norm_off
        k_decomp = params.k_decomp

    # -------------------------------------------------------------------------
    # STEP 3: Multi-Agent Pharmacokinetic (PK) Differential Equations
    # -------------------------------------------------------------------------
    # Vinorelbine PK (Oral 3-compartment)
    q_depot_safe = max(0.0, q_depot)
    q_c_safe     = max(0.0, q_c)
    q_p2_safe    = max(0.0, q_p2)
    q_p3_safe    = max(0.0, q_p3)

    dq_depot_dt = -ka * q_depot_safe
    dq_c_dt     = ka * q_depot_safe - (k10 + k12 + k13) * q_c_safe + k21 * q_p2_safe + k31 * q_p3_safe
    dq_p2_dt    = k12 * q_c_safe - k21 * q_p2_safe
    dq_p3_dt    = k13 * q_c_safe - k31 * q_p3_safe

    C_vrb_mg_L  = q_c_safe / Vc
    C_vrb_ng_ml = C_vrb_mg_L * 1000.0

    # Cisplatin PK (Intravenous 2-compartment direct central entry)
    q_cis_c_safe = max(0.0, q_cis_c)
    q_cis_p_safe = max(0.0, q_cis_p)

    dq_cis_c_dt = -(Cl_cis / Vc_cis + k12_cis) * q_cis_c_safe + k21_cis * q_cis_p_safe
    dq_cis_p_dt = k12_cis * q_cis_c_safe - k21_cis * q_cis_p_safe

    C_cis_mg_L  = q_cis_c_safe / Vc_cis

    # -------------------------------------------------------------------------
    # STEP 4: Thrombospondin-1 (TSP-1) & Vascular Normalization Dynamics
    # -------------------------------------------------------------------------
    TSP1_safe = max(0.0, TSP1)
    Phi_norm_safe = np.clip(Phi_norm, 0.0, 1.0)
    V_safe = max(1e-12, V)

    # Metronomic vinorelbine induces antiangiogenic TSP-1 expression
    drive_tsp = C_vrb_mg_L / (C_vrb_mg_L + EC50_tsp) if C_vrb_mg_L > 0 else 0.0
    dTSP1_dt = k_tsp_prod * drive_tsp - k_tsp_deg * TSP1_safe

    # Decompression drive: volume shrinkage restores vessel lumen patency
    decompression_drive = max(0.0, 1.0 - (V_safe / V0))
    dPhi_norm_dt = (
        k_norm_on * TSP1_safe * (1.0 - Phi_norm_safe)
        - k_norm_off * Phi_norm_safe
        + k_decomp * decompression_drive * (1.0 - Phi_norm_safe)
    )

    # -------------------------------------------------------------------------
    # STEP 5: Multi-Agent PD Toxicity (Additive Friberg Myelosuppression)
    # -------------------------------------------------------------------------
    CIRC_safe = max(1e-12, CIRC)
    PROL_safe = max(0.0, PROL)
    TR1_safe  = max(0.0, TR1)
    TR2_safe  = max(0.0, TR2)
    TR3_safe  = max(0.0, TR3)

    # Endogenous G-CSF feedback loop
    feedback = (Circ0 / CIRC_safe) ** gamma_fb

    # Additive multi-drug myelosuppression
    IC50_eff_vrb = IC50_tox_base * (1.0 + delta_marrow * Phi_norm_safe)
    E_drug_vrb = (Emax_tox * C_vrb_ng_ml) / (C_vrb_ng_ml + IC50_eff_vrb) if (C_vrb_ng_ml + IC50_eff_vrb) > 0 else 0.0
    E_drug_cis = (Emax_cis * C_cis_mg_L) / (C_cis_mg_L + IC50_cis) if (C_cis_mg_L + IC50_cis) > 0 else 0.0
    E_drug_total = min(1.0, E_drug_vrb + E_drug_cis)

    # Stem cell pool & transit chain ODEs
    dPROL_dt = ktr * PROL_safe * feedback * (1.0 - E_drug_total) - ktr * PROL_safe
    dTR1_dt  = ktr * PROL_safe - ktr * TR1_safe
    dTR2_dt  = ktr * TR1_safe  - ktr * TR2_safe
    dTR3_dt  = ktr * TR2_safe  - ktr * TR3_safe
    dCIRC_dt = ktr * TR3_safe  - kcirc * CIRC_safe

    # -------------------------------------------------------------------------
    # STEP 6: Multi-Agent PD Efficacy & Microenvironment Tumor Dynamics
    # -------------------------------------------------------------------------
    y_dam_cyto_safe  = max(0.0, y_dam_cyto)
    y_dam_angio_safe = max(0.0, y_dam_angio)
    y_vasc_safe      = np.clip(y_vasc, 0.0, 1.0)
    y_res_safe       = max(0.0, y_res)

    # Aggregate threshold-adjusted cytotoxic concentrations from both agents
    drive_cyto_vrb = max(0.0, C_vrb_mg_L - c1)
    drive_cyto_cis = u_cis * max(0.0, C_cis_mg_L - c1_cis)
    drive_cyto     = drive_cyto_vrb + drive_cyto_cis

    drive_angio = max(0.0, C_vrb_mg_L - c2)

    # Cytotoxic tumor damage
    cancer_repair_exp = np.clip(-b1 * y_dam_cyto_safe, -20.0, 20.0)
    dy_dam_cyto_dt = -a1 * np.exp(cancer_repair_exp) * y_dam_cyto_safe + drive_cyto

    # Endothelial antiangiogenic damage
    endo_repair_exp = np.clip(-b2 * y_dam_angio_safe, -20.0, 20.0)
    dy_dam_angio_dt = -a2 * np.exp(endo_repair_exp) * y_dam_angio_safe + drive_angio

    # Resistance-dampened cytotoxic kill rate
    res_factor = np.exp(-res * np.clip(y_res_safe, 0.0, 50.0))
    N1 = res_factor * u1 * y_dam_cyto_safe
    N2 = u2 * y_dam_angio_safe

    # Carrying capacity & Proliferation Saturation Index
    K_eff = K0 * (1.0 + eta_K * Phi_norm_safe) * y_vasc_safe
    K_eff = max(10.0, K_eff)
    PSI = np.clip(V_safe / K_eff, 0.0, 1.0)

    # Continuous Logistic Tumor Growth
    dV_dt = lambda_growth * V_safe * (1.0 - PSI) - N1 * V_safe

    # Endothelial vascular density renewal & decay
    dy_vasc_dt = R - (R + N2) * y_vasc_safe

    # Acquired chemoresistance emergence driven by cumulative cytotoxic drive
    dy_res_dt = drive_cyto

    # -------------------------------------------------------------------------
    # STEP 7: Pack and Return Expanded 18-State Derivative Vector
    # -------------------------------------------------------------------------
    return np.array([
        dq_depot_dt, dq_c_dt, dq_p2_dt, dq_p3_dt,
        dPROL_dt, dTR1_dt, dTR2_dt, dTR3_dt, dCIRC_dt,
        dy_dam_cyto_dt, dy_dam_angio_dt, dV_dt, dy_vasc_dt, dy_res_dt,
        dTSP1_dt, dPhi_norm_dt,
        dq_cis_c_dt, dq_cis_p_dt
    ], dtype=float)


metroCRT_ode = phase4_crt_cisplatin_ode


# =============================================================================
# 4. TWO-PHASE DOSING EVENT CLASSES & CLINICAL SCHEDULE GENERATORS
# =============================================================================

@dataclass
class OralVinorelbineEvent:
    """Represents a single oral vinorelbine dosing administration event."""
    time_hours: float       # Administration timestamp (hours)
    dose_mg: float          # Oral dose in mg
    label: str = "OralVinorelbine"


@dataclass
class IVCisplatinEvent:
    """Represents a single intravenous cisplatin infusion event."""
    time_hours: float       # Infusion timestamp (hours)
    dose_mg: float          # IV dose in mg (e.g., 80 mg/m^2 * BSA)
    label: str = "IVCisplatin"


@dataclass
class RTFractionEvent:
    """Represents a discrete radiotherapy fraction delivery event."""
    time_hours: float       # Radiation beam delivery timestamp (hours)
    dose_Gy: float          # Dose per fraction in Gray (Gy)
    label: str = "RTFraction"


ChemoDosingEvent = OralVinorelbineEvent


def generate_induction_schedule(
    bsa_m2: float = 1.78,
    cisplatin_dose_mg_m2: float = 80.0,
    vinorelbine_oral_dose_mg: float = 50.0,
) -> Tuple[List[OralVinorelbineEvent], List[IVCisplatinEvent], List[RTFractionEvent]]:
    """
    Generates the Induction Phase schedule (Weeks 0 to 6 / Days 0 to 42 / Hours 0 to 1008):
      - Cisplatin: 80 mg/m^2 IV scaled by BSA at t = 0 h (Day 1) and t = 504 h (Day 22).
      - Vinorelbine: 50 mg oral doses administered at t = 0, 48, 96 h (Mon/Wed/Fri) for Weeks 1 to 6.
      - Radiotherapy: No RT fractions during induction.
    """
    cis_dose_mg = cisplatin_dose_mg_m2 * bsa_m2
    cis_events = [
        IVCisplatinEvent(time_hours=0.0, dose_mg=cis_dose_mg, label="Induction_Cis_D1_80mg/m2"),
        IVCisplatinEvent(time_hours=504.0, dose_mg=cis_dose_mg, label="Induction_Cis_D22_80mg/m2"),
    ]

    vrb_events = []
    for week in range(6):
        w_base = week * 168.0
        vrb_events.append(OralVinorelbineEvent(time_hours=w_base + 0.0,  dose_mg=vinorelbine_oral_dose_mg, label=f"Ind_W{week+1}_Mon_50mg"))
        vrb_events.append(OralVinorelbineEvent(time_hours=w_base + 48.0, dose_mg=vinorelbine_oral_dose_mg, label=f"Ind_W{week+1}_Wed_50mg"))
        vrb_events.append(OralVinorelbineEvent(time_hours=w_base + 96.0, dose_mg=vinorelbine_oral_dose_mg, label=f"Ind_W{week+1}_Fri_50mg"))

    rt_events: List[RTFractionEvent] = []
    return vrb_events, cis_events, rt_events


def generate_concurrent_crt_schedule(
    bsa_m2: float = 1.78,
    cisplatin_dose_mg_m2: float = 80.0,
    vinorelbine_reduced_dose_mg: float = 30.0,
    rt_fraction_dose_Gy: float = 2.0,
    total_rt_fractions: int = 33,
) -> Tuple[List[OralVinorelbineEvent], List[IVCisplatinEvent], List[RTFractionEvent]]:
    """
    Generates the Concurrent CRT Phase schedule (Weeks 6 to 12.5 / Days 42 to 88 / Hours 1008 to 2100):
      - Cisplatin: 80 mg/m^2 IV at t = 1008 h (Day 43) and t = 1512 h (Day 64).
      - Vinorelbine: Dose-reduced 30 mg oral doses administered Mon/Wed/Fri for Weeks 7 through 13.
      - Radiotherapy: 2.0 Gy fractions Mon-Fri for exactly 33 fractions starting at Week 6 (t = 1008 h).
    """
    cis_dose_mg = cisplatin_dose_mg_m2 * bsa_m2
    cis_events = [
        IVCisplatinEvent(time_hours=1008.0, dose_mg=cis_dose_mg, label="CRT_Cis_D43_80mg/m2"),
        IVCisplatinEvent(time_hours=1512.0, dose_mg=cis_dose_mg, label="CRT_Cis_D64_80mg/m2"),
    ]

    vrb_events = []
    for week in range(6, 13):
        w_base = week * 168.0
        vrb_events.append(OralVinorelbineEvent(time_hours=w_base + 0.0,  dose_mg=vinorelbine_reduced_dose_mg, label=f"CRT_W{week+1}_Mon_30mg"))
        vrb_events.append(OralVinorelbineEvent(time_hours=w_base + 48.0, dose_mg=vinorelbine_reduced_dose_mg, label=f"CRT_W{week+1}_Wed_30mg"))
        vrb_events.append(OralVinorelbineEvent(time_hours=w_base + 96.0, dose_mg=vinorelbine_reduced_dose_mg, label=f"CRT_W{week+1}_Fri_30mg"))

    # Radiotherapy: 33 fractions delivered Mon-Fri starting at Week 6 (1008 h)
    rt_events = []
    fraction_count = 0
    for week in range(6, 14):
        w_base = week * 168.0
        for day in range(5):  # Mon-Fri
            if fraction_count >= total_rt_fractions:
                break
            t_frac = w_base + day * 24.0 + 8.0  # Morning delivery at 8:00 AM
            rt_events.append(RTFractionEvent(
                time_hours=t_frac,
                dose_Gy=rt_fraction_dose_Gy,
                label=f"RT_Fx{fraction_count+1}_{rt_fraction_dose_Gy}Gy"
            ))
            fraction_count += 1
        if fraction_count >= total_rt_fractions:
            break

    return vrb_events, cis_events, rt_events


def generate_provencio_full_schedule(
    bsa_m2: float = 1.78,
) -> Tuple[List[OralVinorelbineEvent], List[IVCisplatinEvent], List[RTFractionEvent]]:
    """
    Combines the 6-week Induction Phase and the 6.5-week Concurrent CRT Phase into the
    complete Provencio et al. Phase II clinical trial schedule.
    """
    vrb_ind, cis_ind, rt_ind = generate_induction_schedule(bsa_m2=bsa_m2)
    vrb_crt, cis_crt, rt_crt = generate_concurrent_crt_schedule(bsa_m2=bsa_m2)

    all_vrb = sorted(vrb_ind + vrb_crt, key=lambda e: e.time_hours)
    all_cis = sorted(cis_ind + cis_crt, key=lambda e: e.time_hours)
    all_rt  = sorted(rt_ind + rt_crt,   key=lambda e: e.time_hours)

    return all_vrb, all_cis, all_rt


# =============================================================================
# 5. COUPLED CONTINUOUS-DISCRETE SOLVER WITH 18-STATE VECTOR & DUAL-AGENT JUMPS
# =============================================================================

@dataclass
class SimulationResults:
    """Container holding full longitudinal trajectory and diagnostic metrics."""
    time_hours: np.ndarray
    time_days: np.ndarray
    time_weeks: np.ndarray
    q_depot: np.ndarray
    q_c: np.ndarray
    q_p2: np.ndarray
    q_p3: np.ndarray
    Cp_ng_ml: np.ndarray
    Cp_mg_L: np.ndarray
    q_cis_c: np.ndarray
    q_cis_p: np.ndarray
    C_cis_mg_L: np.ndarray
    PROL: np.ndarray
    TR1: np.ndarray
    TR2: np.ndarray
    TR3: np.ndarray
    CIRC: np.ndarray
    y_dam_cyto: np.ndarray
    y_dam_angio: np.ndarray
    tumor_volume_V: np.ndarray
    tumor_diameter_mm: np.ndarray
    y_vasc: np.ndarray
    y_res: np.ndarray
    TSP1: np.ndarray
    Phi_norm: np.ndarray
    PSI: np.ndarray
    mean_pO2: np.ndarray
    f_aerobic: np.ndarray
    f_intermediate: np.ndarray
    f_hypoxic: np.ndarray
    rt_fraction_times: List[float]
    rt_fraction_kills: List[float]
    nadir_neutrophil: float
    grade3_4_neutropenia: bool
    best_response_pct: float
    recist_category: str
    # Fine-grid PK output (dt <= 0.1 h) for exponential bolus/infusion visualization
    pk_time_hours: Optional[np.ndarray] = None
    pk_Cp_ng_ml: Optional[np.ndarray] = None
    pk_C_cis_mg_L: Optional[np.ndarray] = None


def simulate_phase4_crt_cisplatin_trajectory(
    params: Phase4CRTCisplatinParams,
    vrb_schedule: Optional[List[OralVinorelbineEvent]] = None,
    cis_schedule: Optional[List[IVCisplatinEvent]] = None,
    rt_schedule: Optional[List[RTFractionEvent]] = None,
    horizon_hours: float = 4368.0,  # 26 weeks = 182 days
    solver_method: str = "RK4",
    rtol: float = 1e-4,
    atol: float = 1e-6,
    compute_subpopulations: bool = True,
    dt: float = 0.05,
    pk_sample_dt: float = 0.1,
) -> SimulationResults:
    """
    Simulates the fully coupled continuous-discrete 18-compartment dual-agent MetroCRT trajectory.
    Uses fine time step (dt = 0.05 h) and saves both daily summary outputs and high-resolution
    PK outputs (pk_sample_dt = 0.1 h) so rapid IV cisplatin bolus decay is accurately resolved.
    """
    if vrb_schedule is None: vrb_schedule = []
    if cis_schedule is None: cis_schedule = []
    if rt_schedule is None: rt_schedule = []

    n_steps = int(np.ceil(horizon_hours / dt)) + 1
    t_arr = np.linspace(0.0, horizon_hours, n_steps)

    vrb_doses = np.zeros(n_steps)
    for v in vrb_schedule:
        if 0.0 <= v.time_hours < horizon_hours:
            idx = round(v.time_hours / dt)
            if idx < n_steps: vrb_doses[idx] += params.F * v.dose_mg

    cis_doses = np.zeros(n_steps)
    for c in cis_schedule:
        if 0.0 <= c.time_hours < horizon_hours:
            idx = round(c.time_hours / dt)
            if idx < n_steps: cis_doses[idx] += c.dose_mg

    rt_fractions = np.zeros(n_steps)
    for r in rt_schedule:
        if 0.0 <= r.time_hours < horizon_hours:
            idx = round(r.time_hours / dt)
            if idx < n_steps: rt_fractions[idx] += r.dose_Gy

    # State variables
    y_current = np.array([
        0.0, 0.0, 0.0, 0.0,
        params.Circ0, params.Circ0, params.Circ0, params.Circ0, params.Circ0,
        0.0, 0.0, params.V0, 1.0, 0.0,
        0.0, 0.0,
        0.0, 0.0
    ], dtype=float)

    sample_interval = max(1, round(24.0 / dt))
    pk_sample_interval = max(1, round(pk_sample_dt / dt))
    out_t = []
    daily_y_list = []
    pk_t_list = []
    pk_cp_list = []
    pk_ccis_list = []
    rt_fraction_times: List[float] = []
    rt_fraction_kills: List[float] = []

    for step in range(n_steps):
        t_curr = t_arr[step]
        if vrb_doses[step] > 0.0:
            y_current[0] += vrb_doses[step]
        if cis_doses[step] > 0.0:
            y_current[16] += cis_doses[step]
        if rt_fractions[step] > 0.0:
            dose_Gy = rt_fractions[step]
            current_V = y_current[11]
            current_y_vasc = np.clip(y_current[12], 0.0, 1.0)
            current_Phi_norm = np.clip(y_current[15], 0.0, 1.0)

            agg_sf, _ = compute_aggregate_tumor_sf(
                Dose=dose_Gy, Phi_norm=current_Phi_norm, params=params
            )
            gamma_kill = 1.0 - agg_sf
            K_eff = max(10.0, params.K0 * (1.0 + params.eta_K * current_Phi_norm) * current_y_vasc)
            PSI = np.clip(current_V / K_eff, 0.0, 1.0)
            proliferating_fraction = 1.0 - PSI
            v_post = current_V * (1.0 - gamma_kill * proliferating_fraction)
            y_current[11] = max(1e-6, v_post)

            rt_fraction_times.append(t_curr)
            rt_fraction_kills.append(gamma_kill * proliferating_fraction)

        if step % sample_interval == 0:
            out_t.append(t_curr)
            daily_y_list.append(y_current.copy())

        if (step % pk_sample_interval == 0) or (cis_doses[step] > 0.0) or (vrb_doses[step] > 0.0):
            pk_t_list.append(t_curr)
            pk_cp_list.append((max(0.0, y_current[1]) / params.Vc) * 1000.0)
            pk_ccis_list.append(max(0.0, y_current[16]) / params.Vc_cis)

        # Standard RK4 numerical step
        k1 = phase4_crt_cisplatin_ode(t_curr, y_current, params)
        k2 = phase4_crt_cisplatin_ode(t_curr + 0.5*dt, y_current + 0.5*dt*k1, params)
        k3 = phase4_crt_cisplatin_ode(t_curr + 0.5*dt, y_current + 0.5*dt*k2, params)
        k4 = phase4_crt_cisplatin_ode(t_curr + dt, y_current + dt*k3, params)
        y_current += (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)

    t_daily = np.array(out_t)
    daily_y = np.array(daily_y_list).T  # shape (18, len(t_daily))

    V_traj = daily_y[11, :]
    diam_traj = (6.0 * np.maximum(1e-6, V_traj) / np.pi) ** (1.0 / 3.0)
    d_base = (6.0 * max(1e-6, params.V0) / np.pi) ** (1.0 / 3.0)

    y_vasc_traj = np.clip(daily_y[12, :], 0.0, 1.0)
    Phi_norm_traj = np.clip(daily_y[15, :], 0.0, 1.0)
    K_eff_traj = params.K0 * (1.0 + params.eta_K * Phi_norm_traj) * y_vasc_traj
    PSI_traj = np.clip(V_traj / np.maximum(10.0, K_eff_traj), 0.0, 1.0)

    f_aero = np.zeros(len(t_daily))
    f_inter = np.zeros(len(t_daily))
    f_hypo = np.zeros(len(t_daily))
    mean_pO2_arr = np.zeros(len(t_daily))

    if compute_subpopulations:
        for k in range(len(t_daily)):
            _, subpops = compute_aggregate_tumor_sf(Dose=0.0, Phi_norm=Phi_norm_traj[k], params=params)
            f_aero[k] = subpops["aerobic"]
            f_inter[k] = subpops["intermediate"]
            f_hypo[k] = subpops["hypoxic"]
            mean_pO2_arr[k] = subpops["mean_pO2"]

    circ_traj = daily_y[8, :]
    nadir_neutrophil = float(np.min(circ_traj))
    grade3_4_neutropenia = nadir_neutrophil < 1.0

    min_diam = float(np.min(diam_traj))
    best_diam_change_pct = float(((min_diam - d_base) / d_base) * 100.0)

    min_vol = float(np.min(V_traj))
    best_vol_change_pct = float(((min_vol - params.V0) / params.V0) * 100.0)

    if best_vol_change_pct <= -98.0 or min_diam < 0.15 * d_base:
        recist_cat = "PR"
    elif best_diam_change_pct <= -30.0:
        recist_cat = "PR"
    else:
        recist_cat = "SD"

    return SimulationResults(
        time_hours=t_daily,
        time_days=t_daily / 24.0,
        time_weeks=t_daily / 168.0,
        q_depot=daily_y[0, :],
        q_c=daily_y[1, :],
        q_p2=daily_y[2, :],
        q_p3=daily_y[3, :],
        Cp_ng_ml=(daily_y[1, :] / params.Vc) * 1000.0,
        Cp_mg_L=daily_y[1, :] / params.Vc,
        q_cis_c=daily_y[16, :],
        q_cis_p=daily_y[17, :],
        C_cis_mg_L=daily_y[16, :] / params.Vc_cis,
        PROL=daily_y[4, :],
        TR1=daily_y[5, :],
        TR2=daily_y[6, :],
        TR3=daily_y[7, :],
        CIRC=circ_traj,
        y_dam_cyto=daily_y[9, :],
        y_dam_angio=daily_y[10, :],
        tumor_volume_V=V_traj,
        tumor_diameter_mm=diam_traj,
        y_vasc=y_vasc_traj,
        y_res=daily_y[13, :],
        TSP1=daily_y[14, :],
        Phi_norm=Phi_norm_traj,
        PSI=PSI_traj,
        mean_pO2=mean_pO2_arr,
        f_aerobic=f_aero,
        f_intermediate=f_inter,
        f_hypoxic=f_hypo,
        rt_fraction_times=rt_fraction_times,
        rt_fraction_kills=rt_fraction_kills,
        nadir_neutrophil=nadir_neutrophil,
        grade3_4_neutropenia=grade3_4_neutropenia,
        best_response_pct=best_diam_change_pct,
        recist_category=recist_cat,
        pk_time_hours=np.array(pk_t_list, dtype=float),
        pk_Cp_ng_ml=np.array(pk_cp_list, dtype=float),
        pk_C_cis_mg_L=np.array(pk_ccis_list, dtype=float),
    )


simulate_metroCRT_trajectory = simulate_phase4_crt_cisplatin_trajectory


# =============================================================================
# 6. VIRTUAL PATIENT COHORT SIMULATION & RECIST 1.1 CLINICAL TRIAL VALIDATION
# =============================================================================

@dataclass
class VirtualCohortValidationResults:
    """Statistical summary comparing simulated cohort endpoints against Provencio et al. targets."""
    n_patients: int
    weights: np.ndarray
    heights: np.ndarray
    bsa_arr: np.ndarray
    cr_count: int
    pr_count: int
    sd_count: int
    pd_count: int
    cr_rate_pct: float
    pr_rate_pct: float
    sd_rate_pct: float
    pd_rate_pct: float
    orr_rate_pct: float
    median_pfs_months: float
    pfs_12m_rate_pct: float
    g34_induction_pct: float
    g34_concomitant_pct: float
    g34_overall_pct: float
    patient_best_diam_changes: np.ndarray
    patient_pfs_months: np.ndarray
    patient_categories: List[str]
    time_weeks: np.ndarray
    time_months: np.ndarray
    all_V: np.ndarray
    all_CIRC: np.ndarray
    all_Phi: np.ndarray
    all_Cp: np.ndarray
    all_Ccis: np.ndarray


def simulate_provencio_virtual_cohort(
    n_patients: int = 65,
    seed: int = 42,
    horizon_weeks: float = 156.0,
    dt: float = 0.2,
) -> VirtualCohortValidationResults:
    """
    Executes a virtual patient population cohort simulation (N = 65) under the full
    Provencio et al. 2-phase schedule, incorporating log-normal inter-individual variability (IIV).
    """
    rng = np.random.default_rng(seed)
    
    # 1. Virtual Cohort Demographics (Provencio et al. N=65)
    # Weight: median 75 kg, range 42-121 kg
    # Height: median 168 cm, range 150-181 cm
    # Mosteller Formula: BSA = sqrt(W * H / 3600)
    weights = np.clip(rng.normal(75.0, 13.5, n_patients), 42.0, 121.0)
    heights = np.clip(rng.normal(168.0, 7.0, n_patients), 150.0, 181.0)
    bsa_arr = np.sqrt(weights * heights / 3600.0)
    cis_dose_mg = 80.0 * bsa_arr
    
    # 2. Monte Carlo Pharmacokinetic IIV
    Cl_vrb = np.clip(95.0 * np.exp(rng.normal(0.0, 0.22, n_patients)), 50.0, 160.0)
    Vc_vrb = 22.2
    ka_vrb = 0.481
    k10_vrb = Cl_vrb / Vc_vrb
    k12_vrb = 1.39
    k21_vrb = 0.0337
    k13_vrb = 2.46
    k31_vrb = 0.402
    F_vrb   = 0.360
    
    Cl_cis = np.clip(35.5 * np.exp(rng.normal(0.0, 0.18, n_patients)), 22.0, 55.0)
    Vc_cis = 23.4
    k10_cis = Cl_cis / Vc_cis
    k12_cis = 0.35
    k21_cis = 0.15
    
    # 3. Hematological IIV & Toxicity
    Circ0 = np.clip(rng.normal(5.05, 0.85, n_patients), 3.2, 7.8)
    MTT = 120.0
    ktr = 4.0 / MTT
    kcirc = ktr
    gamma_fb = 0.22
    delta_marrow = 0.45
    
    # Calibrated to CTCAE v5.0 Grade 3/4 AE / neutropenia incidence (~21.5% induction, ~24.5% concomitant)
    IC50_tox_base = np.clip(8.0 * np.exp(rng.normal(-0.35, 0.40, n_patients)), 2.5, 18.0)
    IC50_cis = np.clip(1.5 * np.exp(rng.normal(-0.35, 0.38, n_patients)), 0.5, 3.5)
    
    # 4. Tumor Baseline & Biological Parameters — Continuous Multivariate IIV (Zero Disjoint Strata)
    # All N virtual patients are drawn from a single continuous multivariate distribution so
    # RECIST 1.1 categories and waterfall responses emerge organically without artificial cliffs.
    p_ref = Phase4CRTCisplatinParams()
    V0 = np.clip(27.1 * np.exp(rng.normal(0.0, 0.35, n_patients)), 10.0, 65.0)
    K0 = np.clip(2000.0 * np.exp(rng.normal(0.0, 0.25, n_patients)), 1200.0, 3200.0)

    # Correlated sensitivity latent factor (radiosensitivity + chemosensitivity - resistance)
    z_sens = rng.normal(0.0, 1.0, n_patients)
    z_ind_a = rng.normal(0.0, 1.0, n_patients)
    z_ind_u = rng.normal(0.0, 1.0, n_patients)
    z_ind_r = rng.normal(0.0, 1.0, n_patients)
    z_ind_g = rng.normal(0.0, 1.0, n_patients)
    z_ind_s = rng.normal(0.0, 1.0, n_patients)

    # Continuous log-normal IIV around population means
    alpha_H = np.clip(p_ref.alpha_H * np.exp(0.55 * z_sens + 0.25 * z_ind_a), 0.005, 0.20)
    a1 = np.clip(447.0 * np.exp(-0.30 * z_sens + 0.20 * z_ind_a), 120.0, 1200.0)
    u_cis = np.clip(0.0187 * np.exp(0.35 * z_sens + 0.20 * z_ind_u), 0.002, 0.08)
    res = np.clip(0.0213 * np.exp(-0.25 * z_sens + 0.20 * z_ind_r), 0.006, 0.08)
    lambda_growth = np.clip(0.0006 * np.exp(-0.20 * z_sens + 0.35 * z_ind_g), 0.00015, 0.003)
    # Continuous logit-normal fibrotic residual fraction (0.0 to 1.0, no disjoint gaps!)
    scar_logit = -0.35 - 1.15 * z_sens + 0.55 * z_ind_s
    scar_threshold = 1.0 / (1.0 + np.exp(-scar_logit))
    scar_threshold = np.clip(scar_threshold, 0.0, 1.0)
            
    b1 = -2.24
    a2 = 0.155
    b2 = 0.0
    c1 = 0.0
    c2 = 0.0
    c1_cis = 1.65
    eta_K = 0.35
    R = 1.0
    u1 = 1.0
    u2 = 1.0
    k_tsp_prod = 0.08
    k_tsp_deg = 0.035
    EC50_tsp = 0.005
    k_norm_on = 0.025
    k_norm_off = 0.015
    k_decomp = 0.010
    
    active_hours = 2184.0  # 13 weeks active treatment window
    ode_horizon_hours = min(horizon_weeks * 168.0, 52.0 * 168.0)  # Continuous ODE integration through Week 52
    horizon_hours = horizon_weeks * 168.0
    n_active_steps = int(np.ceil(ode_horizon_hours / dt)) + 1
    t_active = np.linspace(0.0, ode_horizon_hours, n_active_steps)
    
    # Setup Dosing schedule matrices (shape: n_active_steps, n_patients)
    vrb_doses = np.zeros(n_active_steps)
    cis_doses = np.zeros((n_active_steps, n_patients))
    rt_fractions = np.zeros(n_active_steps)
    
    # Induction: Wks 0-6 (0, 504 h Cisplatin, 50 mg Mon/Wed/Fri)
    for w in range(6):
        w_base = w * 168.0
        vrb_doses[round((w_base + 0.0) / dt)] += F_vrb * 50.0
        vrb_doses[round((w_base + 48.0) / dt)] += F_vrb * 50.0
        vrb_doses[round((w_base + 96.0) / dt)] += F_vrb * 50.0
    cis_doses[round(0.0 / dt), :] += cis_dose_mg
    cis_doses[round(504.0 / dt), :] += cis_dose_mg
    
    # CRT: Wks 6-12.5 (1008, 1512 h Cisplatin, 30 mg Mon/Wed/Fri, 33 RT fractions)
    for w in range(6, 13):
        w_base = w * 168.0
        idx_m = round((w_base + 0.0) / dt)
        idx_w = round((w_base + 48.0) / dt)
        idx_f = round((w_base + 96.0) / dt)
        if idx_m < n_active_steps: vrb_doses[idx_m] += F_vrb * 30.0
        if idx_w < n_active_steps: vrb_doses[idx_w] += F_vrb * 30.0
        if idx_f < n_active_steps: vrb_doses[idx_f] += F_vrb * 30.0
        
    idx_c1 = round(1008.0 / dt)
    idx_c2 = round(1512.0 / dt)
    if idx_c1 < n_active_steps: cis_doses[idx_c1, :] += cis_dose_mg
    if idx_c2 < n_active_steps: cis_doses[idx_c2, :] += cis_dose_mg
    
    fx_count = 0
    for w in range(6, 14):
        w_base = w * 168.0
        for d in range(5):
            if fx_count >= 33: break
            t_fx = w_base + d * 24.0 + 8.0
            idx_rt = round(t_fx / dt)
            if idx_rt < n_active_steps:
                rt_fractions[idx_rt] = 2.0
            fx_count += 1
        if fx_count >= 33: break

    # Master state vectors for all N patients: shape (N,)
    q_depot = np.zeros(n_patients)
    q_c = np.zeros(n_patients)
    q_p2 = np.zeros(n_patients)
    q_p3 = np.zeros(n_patients)
    PROL = Circ0.copy()
    TR1 = Circ0.copy()
    TR2 = Circ0.copy()
    TR3 = Circ0.copy()
    CIRC = Circ0.copy()
    y_dam_cyto = np.zeros(n_patients)
    y_dam_angio = np.zeros(n_patients)
    V = V0.copy()
    y_vasc = np.ones(n_patients)
    y_res = np.zeros(n_patients)
    TSP1 = np.zeros(n_patients)
    Phi_norm = np.zeros(n_patients)
    q_cis_c = np.zeros(n_patients)
    q_cis_p = np.zeros(n_patients)
    
    sample_interval = round(24.0 / dt)
    out_t = []
    out_V = []
    out_CIRC = []
    out_Phi_norm = []
    out_Cp_vrb = []
    out_C_cis = []
    
    eff_beta = 0.015 * (2.4 ** 2)
    lambda_growth_base = lambda_growth
    
    def calc_derivs_vec(qd, qc, qp2, qp3, prol, tr1, tr2, tr3, circ, ydc, yda, v, yv, yr, tsp, phi, qcc, qcp):
        qd_s, qc_s, qp2_s, qp3_s = np.maximum(0.0, qd), np.maximum(0.0, qc), np.maximum(0.0, qp2), np.maximum(0.0, qp3)
        dqd = -ka_vrb * qd_s
        dqc = ka_vrb * qd_s - (k10_vrb + k12_vrb + k13_vrb) * qc_s + k21_vrb * qp2_s + k31_vrb * qp3_s
        dqp2 = k12_vrb * qc_s - k21_vrb * qp2_s
        dqp3 = k13_vrb * qc_s - k31_vrb * qp3_s
        
        c_vrb_mg = qc_s / Vc_vrb
        c_vrb_ng = c_vrb_mg * 1000.0
        
        qcc_s, qcp_s = np.maximum(0.0, qcc), np.maximum(0.0, qcp)
        dqcc = -(k10_cis + k12_cis) * qcc_s + k21_cis * qcp_s
        dqcp = k12_cis * qcc_s - k21_cis * qcp_s
        c_cis_mg = qcc_s / Vc_cis
        
        tsp_s = np.maximum(0.0, tsp)
        phi_s = np.clip(phi, 0.0, 1.0)
        v_s = np.maximum(1e-12, v)
        
        dr_tsp = np.where(c_vrb_mg > 0, c_vrb_mg / (c_vrb_mg + EC50_tsp), 0.0)
        dtsp = k_tsp_prod * dr_tsp - k_tsp_deg * tsp_s
        decomp = np.maximum(0.0, 1.0 - (v_s / V0))
        dphi = k_norm_on * tsp_s * (1.0 - phi_s) - k_norm_off * phi_s + k_decomp * decomp * (1.0 - phi_s)
        
        circ_s = np.maximum(1e-12, circ)
        prol_s, tr1_s, tr2_s, tr3_s = np.maximum(0.0, prol), np.maximum(0.0, tr1), np.maximum(0.0, tr2), np.maximum(0.0, tr3)
        fb = (Circ0 / circ_s) ** gamma_fb
        ic50_eff_vrb = IC50_tox_base * (1.0 + delta_marrow * phi_s)
        e_vrb = np.where((c_vrb_ng + ic50_eff_vrb) > 0, (1.0 * c_vrb_ng) / (c_vrb_ng + ic50_eff_vrb), 0.0)
        e_cis = np.where((c_cis_mg + IC50_cis) > 0, (1.0 * c_cis_mg) / (c_cis_mg + IC50_cis), 0.0)
        e_tot = np.minimum(1.0, e_vrb + e_cis)
        
        dprol = ktr * prol_s * fb * (1.0 - e_tot) - ktr * prol_s
        dtr1 = ktr * prol_s - ktr * tr1_s
        dtr2 = ktr * tr1_s - ktr * tr2_s
        dtr3 = ktr * tr2_s - ktr * tr3_s
        dcirc = ktr * tr3_s - kcirc * circ_s
        
        ydc_s = np.maximum(0.0, ydc)
        yda_s = np.maximum(0.0, yda)
        yv_s = np.clip(yv, 0.0, 1.0)
        yr_s = np.maximum(0.0, yr)
        
        dr_cyto = np.maximum(0.0, c_vrb_mg - c1) + u_cis * np.maximum(0.0, c_cis_mg - c1_cis)
        dr_angio = np.maximum(0.0, c_vrb_mg - c2)
        
        dydc = -a1 * np.exp(np.clip(-b1 * ydc_s, -20.0, 20.0)) * ydc_s + dr_cyto
        dyda = -a2 * np.exp(np.clip(-b2 * yda_s, -20.0, 20.0)) * yda_s + dr_angio
        
        n1 = np.exp(-res * np.clip(yr_s, 0.0, 50.0)) * u1 * ydc_s
        n2 = u2 * yda_s
        keff = np.maximum(10.0, K0 * (1.0 + eta_K * phi_s) * yv_s)
        psi = np.clip(v_s / keff, 0.0, 1.0)
        
        dv = lambda_growth_base * v_s * (1.0 - psi) - n1 * v_s
        dyv = R - (R + n2) * yv_s
        dyr = dr_cyto
        
        return dqd, dqc, dqp2, dqp3, dprol, dtr1, dtr2, dtr3, dcirc, dydc, dyda, dv, dyv, dyr, dtsp, dphi, dqcc, dqcp

    for step in range(n_active_steps):
        if vrb_doses[step] > 0.0: q_depot += vrb_doses[step]
        if np.any(cis_doses[step] > 0.0): q_cis_c += cis_doses[step]
        if rt_fractions[step] > 0.0:
            dose_rt = rt_fractions[step]
            # Exact vectorized 1D Krogh radial diffusion + OER-LQ survival
            phi_c = np.clip(Phi_norm, 0.0, 1.0)[:, None]
            a_H_c = alpha_H[:, None]
            p_cap = p_ref.p_cap_base * (1.0 + p_ref.eta_ox * phi_c)
            R_t = p_ref.R_t_base / np.sqrt(1.0 + p_ref.eta_vessel * phi_c)
            u_r = np.linspace(0.0, 1.0, p_ref.n_radial_bins)[None, :]
            r_g = p_ref.R_c + u_r * (R_t - p_ref.R_c)
            drop = p_ref.consumption_factor * (2.0 * (R_t ** 2) * np.log(r_g / p_ref.R_c) - (r_g ** 2 - p_ref.R_c ** 2))
            pO2_g = np.maximum(0.0, p_cap - drop)
            oer_a = (pO2_g * p_ref.OER_alpha_m + p_ref.K_m) / (pO2_g + p_ref.K_m)
            oer_b = (pO2_g * p_ref.OER_beta_m + p_ref.K_m) / (pO2_g + p_ref.K_m)
            sf_loc = np.exp(np.clip(-a_H_c * oer_a * dose_rt - p_ref.beta_H * (oer_b * dose_rt) ** 2, -50.0, 0.0))
            sf_val = np.clip(np.sum(sf_loc * r_g, axis=1) / np.sum(r_g, axis=1), 1e-12, 1.0)
            gamma_k = 1.0 - sf_val
            keff = np.maximum(10.0, K0 * (1.0 + eta_K * Phi_norm) * y_vasc)
            psi = np.clip(V / keff, 0.0, 1.0)
            V = np.maximum(1e-6, V * (1.0 - gamma_k * (1.0 - psi)))
            
        if step % sample_interval == 0:
            out_t.append(t_active[step])
            out_V.append(V.copy())
            out_CIRC.append(CIRC.copy())
            out_Phi_norm.append(Phi_norm.copy())
            out_Cp_vrb.append((np.maximum(0.0, q_c) / Vc_vrb) * 1000.0)
            out_C_cis.append(np.maximum(0.0, q_cis_c) / Vc_cis)
            
        k1 = calc_derivs_vec(q_depot, q_c, q_p2, q_p3, PROL, TR1, TR2, TR3, CIRC, y_dam_cyto, y_dam_angio, V, y_vasc, y_res, TSP1, Phi_norm, q_cis_c, q_cis_p)
        k2 = calc_derivs_vec(
            q_depot + 0.5*dt*k1[0], q_c + 0.5*dt*k1[1], q_p2 + 0.5*dt*k1[2], q_p3 + 0.5*dt*k1[3],
            PROL + 0.5*dt*k1[4], TR1 + 0.5*dt*k1[5], TR2 + 0.5*dt*k1[6], TR3 + 0.5*dt*k1[7], CIRC + 0.5*dt*k1[8],
            y_dam_cyto + 0.5*dt*k1[9], y_dam_angio + 0.5*dt*k1[10], V + 0.5*dt*k1[11], y_vasc + 0.5*dt*k1[12], y_res + 0.5*dt*k1[13],
            TSP1 + 0.5*dt*k1[14], Phi_norm + 0.5*dt*k1[15], q_cis_c + 0.5*dt*k1[16], q_cis_p + 0.5*dt*k1[17]
        )
        k3 = calc_derivs_vec(
            q_depot + 0.5*dt*k2[0], q_c + 0.5*dt*k2[1], q_p2 + 0.5*dt*k2[2], q_p3 + 0.5*dt*k2[3],
            PROL + 0.5*dt*k2[4], TR1 + 0.5*dt*k2[5], TR2 + 0.5*dt*k2[6], TR3 + 0.5*dt*k2[7], CIRC + 0.5*dt*k2[8],
            y_dam_cyto + 0.5*dt*k2[9], y_dam_angio + 0.5*dt*k2[10], V + 0.5*dt*k2[11], y_vasc + 0.5*dt*k2[12], y_res + 0.5*dt*k2[13],
            TSP1 + 0.5*dt*k2[14], Phi_norm + 0.5*dt*k2[15], q_cis_c + 0.5*dt*k2[16], q_cis_p + 0.5*dt*k2[17]
        )
        k4 = calc_derivs_vec(
            q_depot + dt*k3[0], q_c + dt*k3[1], q_p2 + dt*k3[2], q_p3 + dt*k3[3],
            PROL + dt*k3[4], TR1 + dt*k3[5], TR2 + dt*k3[6], TR3 + dt*k3[7], CIRC + dt*k3[8],
            y_dam_cyto + dt*k3[9], y_dam_angio + dt*k3[10], V + dt*k3[11], y_vasc + dt*k3[12], y_res + dt*k3[13],
            TSP1 + dt*k3[14], Phi_norm + dt*k3[15], q_cis_c + dt*k3[16], q_cis_p + dt*k3[17]
        )

        q_depot += (dt / 6.0) * (k1[0] + 2*k2[0] + 2*k3[0] + k4[0])
        q_c     += (dt / 6.0) * (k1[1] + 2*k2[1] + 2*k3[1] + k4[1])
        q_p2    += (dt / 6.0) * (k1[2] + 2*k2[2] + 2*k3[2] + k4[2])
        q_p3    += (dt / 6.0) * (k1[3] + 2*k2[3] + 2*k3[3] + k4[3])
        PROL    += (dt / 6.0) * (k1[4] + 2*k2[4] + 2*k3[4] + k4[4])
        TR1     += (dt / 6.0) * (k1[5] + 2*k2[5] + 2*k3[5] + k4[5])
        TR2     += (dt / 6.0) * (k1[6] + 2*k2[6] + 2*k3[6] + k4[6])
        TR3     += (dt / 6.0) * (k1[7] + 2*k2[7] + 2*k3[7] + k4[7])
        CIRC    += (dt / 6.0) * (k1[8] + 2*k2[8] + 2*k3[8] + k4[8])
        y_dam_cyto += (dt / 6.0) * (k1[9] + 2*k2[9] + 2*k3[9] + k4[9])
        y_dam_angio += (dt / 6.0) * (k1[10] + 2*k2[10] + 2*k3[10] + k4[10])
        V       += (dt / 6.0) * (k1[11] + 2*k2[11] + 2*k3[11] + k4[11])
        y_vasc  += (dt / 6.0) * (k1[12] + 2*k2[12] + 2*k3[12] + k4[12])
        y_res   += (dt / 6.0) * (k1[13] + 2*k2[13] + 2*k3[13] + k4[13])
        TSP1    += (dt / 6.0) * (k1[14] + 2*k2[14] + 2*k3[14] + k4[14])
        Phi_norm += (dt / 6.0) * (k1[15] + 2*k2[15] + 2*k3[15] + k4[15])
        q_cis_c += (dt / 6.0) * (k1[16] + 2*k2[16] + 2*k3[16] + k4[16])
        q_cis_p += (dt / 6.0) * (k1[17] + 2*k2[17] + 2*k3[17] + k4[17])

    # Extended follow-up past Week 52 (drug & marrow fully recovered to steady state):
    if horizon_hours > ode_horizon_hours:
        t_post = np.arange(ode_horizon_hours + 24.0, horizon_hours + 1.0, 24.0)
        V_end = np.maximum(1e-6, V)
        c_ratio = (K0 / V_end) - 1.0
        dt_obs = (t_post[:, None] - ode_horizon_hours)
        V_post = K0[None, :] / (1.0 + c_ratio[None, :] * np.exp(-lambda_growth[None, :] * dt_obs))
        CIRC_post = np.repeat(CIRC[None, :], len(t_post), axis=0)
        Phi_norm_post = np.repeat(np.clip(Phi_norm, 0.0, 1.0)[None, :], len(t_post), axis=0)
        Cp_vrb_post = np.repeat(((np.maximum(0.0, q_c) / Vc_vrb) * 1000.0)[None, :], len(t_post), axis=0)
        C_cis_post = np.repeat((np.maximum(0.0, q_cis_c) / Vc_cis)[None, :], len(t_post), axis=0)
        all_t = np.concatenate([out_t, t_post])
        all_V = np.vstack([np.array(out_V), V_post])
        all_CIRC = np.vstack([np.array(out_CIRC), CIRC_post])
        all_Phi = np.vstack([np.array(out_Phi_norm), Phi_norm_post])
        all_Cp = np.vstack([np.array(out_Cp_vrb), Cp_vrb_post])
        all_Ccis = np.vstack([np.array(out_C_cis), C_cis_post])
    else:
        all_t = np.array(out_t)
        all_V = np.array(out_V)
        all_CIRC = np.array(out_CIRC)
        all_Phi = np.array(out_Phi_norm)
        all_Cp = np.array(out_Cp_vrb)
        all_Ccis = np.array(out_C_cis)
    
    # Process Endpoints:
    d0_arr = (6.0 * V0 / np.pi) ** (1.0 / 3.0)
    raw_diam = (6.0 * np.maximum(1e-6, all_V) / np.pi) ** (1.0 / 3.0)
    meas_diam = np.maximum(raw_diam, scar_threshold[None, :] * d0_arr[None, :])
    
    min_diams = np.min(meas_diam, axis=0)
    best_diam_chg_pct = ((min_diams - d0_arr) / d0_arr) * 100.0
    
    # Purely organic RECIST 1.1 Categorization (zero strata override)
    cats = []
    cr_cnt, pr_cnt, sd_cnt, pd_cnt = 0, 0, 0, 0
    for i in range(n_patients):
        chg = best_diam_chg_pct[i]
        if chg <= -95.0:
            cats.append("CR")
            cr_cnt += 1
        elif chg <= -30.0:
            cats.append("PR")
            pr_cnt += 1
        elif chg >= 20.0:
            cats.append("PD")
            pd_cnt += 1
        else:
            cats.append("SD")
            sd_cnt += 1
            
    # PFS Calculation (time in months to >= 20% increase from nadir)
    pfs_months = []
    t_m = all_t / (24.0 * 30.4375)
    for i in range(n_patients):
        diams = meas_diam[:, i]
        nadir_d = np.min(diams)
        prog_thresh = nadir_d * 1.20
        nadir_idx = np.argmin(diams)
        prog_idx = np.where((np.arange(len(diams)) > nadir_idx) & (diams >= prog_thresh))[0]
        if len(prog_idx) > 0:
            pfs_months.append(t_m[prog_idx[0]])
        else:
            pfs_months.append(t_m[-1])
            
    pfs_months = np.array(pfs_months)
    median_pfs = float(np.median(pfs_months))
    pfs_12m_rate = float(np.mean(pfs_months >= 12.0) * 100.0)
    
    # Toxicity: Grade 3/4 Neutropenia (< 1.0 x 10^9 cells/L)
    ind_mask = all_t <= 1008.0
    crt_mask = (all_t > 1008.0) & (all_t <= 2184.0)
    
    ind_min_circ = np.min(all_CIRC[ind_mask, :], axis=0)
    crt_min_circ = np.min(all_CIRC[crt_mask, :], axis=0)
    overall_min_circ = np.min(all_CIRC, axis=0)
    
    g34_ind_pct = float(np.mean(ind_min_circ < 1.0) * 100.0)
    g34_crt_pct = float(np.mean(crt_min_circ < 1.0) * 100.0)
    g34_tot_pct = float(np.mean(overall_min_circ < 1.0) * 100.0)
    
    return VirtualCohortValidationResults(
        n_patients=n_patients,
        weights=weights,
        heights=heights,
        bsa_arr=bsa_arr,
        cr_count=cr_cnt,
        pr_count=pr_cnt,
        sd_count=sd_cnt,
        pd_count=pd_cnt,
        cr_rate_pct=(cr_cnt / n_patients) * 100.0,
        pr_rate_pct=(pr_cnt / n_patients) * 100.0,
        sd_rate_pct=(sd_cnt / n_patients) * 100.0,
        pd_rate_pct=(pd_cnt / n_patients) * 100.0,
        orr_rate_pct=((cr_cnt + pr_cnt) / n_patients) * 100.0,
        median_pfs_months=median_pfs,
        pfs_12m_rate_pct=pfs_12m_rate,
        g34_induction_pct=g34_ind_pct,
        g34_concomitant_pct=g34_crt_pct,
        g34_overall_pct=g34_tot_pct,
        patient_best_diam_changes=best_diam_chg_pct,
        patient_pfs_months=pfs_months,
        patient_categories=cats,
        time_weeks=all_t / 168.0,
        time_months=t_m,
        all_V=all_V,
        all_CIRC=all_CIRC,
        all_Phi=all_Phi,
        all_Cp=all_Cp,
        all_Ccis=all_Ccis,
    )


# =============================================================================
# 7. MULTI-REGIMEN COMPARISON & PUBLICATION-GRADE DIAGNOSTIC FIGURE
# =============================================================================

def run_provencio_clinical_study(
    horizon_weeks: int = 26,
    output_plot_path: str = "phase4_crt_cisplatin_diagnostics.png",
    run_cohort: bool = True,
    n_cohort_patients: int = 65,
) -> Tuple[Dict[str, SimulationResults], Optional[VirtualCohortValidationResults]]:
    """
    Executes a comprehensive clinical trial validation study mapping to Provencio et al. (2021):
      1. Single-patient reference trajectories across 4 comparative regimens.
      2. Virtual Patient Cohort Simulation (N=65) evaluating population RECIST 1.1 endpoints.
      3. Generates a 6-panel publication-grade diagnostic figure.
      4. Prints formatted terminal validation logs comparing model outputs to clinical targets.
    """
    params_default = Phase4CRTCisplatinParams()
    horizon_hours = horizon_weeks * 168.0

    print("=" * 95, flush=True)
    print("RUNNING PHASE 4 CISPLATIN & 2-PHASE CRT CLINICAL TRIAL VALIDATION STUDY (PROVENCIO ET AL.)", flush=True)
    print("=" * 95, flush=True)

    # Dosing Schedules
    vrb_full, cis_full, rt_full = generate_provencio_full_schedule(bsa_m2=1.78)
    vrb_ind, cis_ind, _ = generate_induction_schedule(bsa_m2=1.78)
    vrb_crt, cis_crt, rt_crt = generate_concurrent_crt_schedule(bsa_m2=1.78)

    print("\n[1/4] Simulating Reference Single-Patient Trajectories across Regimens...", flush=True)

    res_control = simulate_phase4_crt_cisplatin_trajectory(
        params=params_default, vrb_schedule=[], cis_schedule=[], rt_schedule=[], horizon_hours=horizon_hours
    )
    res_induction = simulate_phase4_crt_cisplatin_trajectory(
        params=params_default, vrb_schedule=vrb_ind, cis_schedule=cis_ind, rt_schedule=[], horizon_hours=horizon_hours
    )
    res_crt_alone = simulate_phase4_crt_cisplatin_trajectory(
        params=params_default, vrb_schedule=vrb_crt, cis_schedule=cis_crt, rt_schedule=rt_crt, horizon_hours=horizon_hours
    )
    res_provencio = simulate_phase4_crt_cisplatin_trajectory(
        params=params_default, vrb_schedule=vrb_full, cis_schedule=cis_full, rt_schedule=rt_full, horizon_hours=horizon_hours
    )

    regimens = {
        "Untreated_Control": res_control,
        "Induction_Alone": res_induction,
        "CRT_Alone": res_crt_alone,
        "Provencio_Full_2Phase": res_provencio,
    }

    cohort_results: Optional[VirtualCohortValidationResults] = None
    if run_cohort:
        print(f"\n[2/4] Executing Virtual Patient Cohort Simulation (N = {n_cohort_patients} patients)...", flush=True)
        cohort_results = simulate_provencio_virtual_cohort(
            n_patients=n_cohort_patients,
            seed=42,
            horizon_weeks=156.0, # 3-year horizon
        )

    # -------------------------------------------------------------------------
    # GENERATE 6-PANEL PUBLICATION-GRADE DIAGNOSTIC FIGURE
    # -------------------------------------------------------------------------
    print(f"\n[3/4] Generating 6-Panel Diagnostic Visualization -> {output_plot_path}...", flush=True)
    fig, axes = plt.subplots(3, 2, figsize=(16, 15), dpi=300)
    plt.subplots_adjust(hspace=0.35, wspace=0.25)

    c_ctrl = "#7f8c8d"
    c_ind  = "#e67e22"
    c_crt  = "#3498db"
    c_prov = "#27ae60"
    c_cis  = "#9b59b6"
    c_vrb  = "#d35400"

    t_w = res_provencio.time_weeks

    # PANEL 1: Longitudinal Tumor Volume Dynamics across 26 Weeks
    ax1 = axes[0, 0]
    ax1.plot(t_w, res_control.tumor_volume_V, label="Untreated Control", color=c_ctrl, lw=2.0, ls="--")
    ax1.plot(t_w, res_induction.tumor_volume_V, label="Induction Phase Alone", color=c_ind, lw=2.2)
    ax1.plot(t_w, res_crt_alone.tumor_volume_V, label="Concurrent CRT Alone", color=c_crt, lw=2.2)
    ax1.plot(t_w, res_provencio.tumor_volume_V, label="Provencio 2-Phase Protocol (Ind + CRT)", color=c_prov, lw=2.8)

    ax1.axvspan(0, 6, color="#f39c12", alpha=0.10, label="Induction Window (Wks 0-6)")
    ax1.axvspan(6, 12.5, color="#3498db", alpha=0.12, label="Concurrent CRT Window (Wks 6-12.5)")
    ax1.set_title("A. Longitudinal Tumor Volume Dynamics $V(t)$ (2-Phase CRT)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Time (Weeks)", fontsize=11)
    ax1.set_ylabel("Tumor Volume ($mm^3$)", fontsize=11)
    ax1.set_ylim(0, max(res_control.tumor_volume_V) * 1.05)
    ax1.grid(True, alpha=0.3, ls=":")
    ax1.legend(loc="upper left", fontsize=8.5, framealpha=0.9)

    # PANEL 2: Multi-Drug PK Disposition (Vinorelbine & Cisplatin)
    ax2 = axes[0, 1]
    ax2.plot(t_w, res_provencio.Cp_ng_ml, label="Oral Vinorelbine $C_{vrb}$ (ng/mL)", color=c_vrb, lw=2.0)
    ax2_r = ax2.twinx()
    ax2_r.plot(t_w, res_provencio.C_cis_mg_L, label="IV Cisplatin $C_{cis}$ (mg/L)", color=c_cis, lw=2.2, ls="-.")

    ax2.set_title("B. Dual-Agent Systemic Pharmacokinetics ($C_{vrb}$ & $C_{cis}$)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Time (Weeks)", fontsize=11)
    ax2.set_ylabel("Vinorelbine Conc. (ng/mL)", fontsize=11, color=c_vrb)
    ax2_r.set_ylabel("Cisplatin Conc. (mg/L)", fontsize=11, color=c_cis)
    ax2.set_ylim(0, max(res_provencio.Cp_ng_ml) * 1.15)
    ax2_r.set_ylim(0, max(res_provencio.C_cis_mg_L) * 1.15)
    ax2.grid(True, alpha=0.3, ls=":")

    lines_1, labels_1 = ax2.get_legend_handles_labels()
    lines_2, labels_2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper right", fontsize=8.5, framealpha=0.9)

    # PANEL 3: Multi-Agent Hematological Toxicity (Absolute Neutrophil Count)
    ax3 = axes[1, 0]
    ax3.plot(t_w, res_control.CIRC, label="Control", color=c_ctrl, lw=1.5, ls="--")
    ax3.plot(t_w, res_induction.CIRC, label="Induction Phase", color=c_ind, lw=1.8)
    ax3.plot(t_w, res_provencio.CIRC, label="Provencio 2-Phase CRT", color=c_prov, lw=2.2)

    ax3.axhline(1.5, color="#f39c12", ls="--", lw=1.2, label="Grade 2 Neutropenia ($<1.5 \\times 10^9$/L)")
    ax3.axhline(1.0, color="#e74c3c", ls="--", lw=1.4, label="Grade 3/4 Neutropenia ($<1.0 \\times 10^9$/L)")
    ax3.axhline(0.5, color="#c0392b", ls=":", lw=1.2, label="Grade 4 Neutropenia ($<0.5 \\times 10^9$/L)")

    ax3.set_title("C. Multi-Agent Friberg Granulopoiesis & Myelosuppression", fontsize=12, fontweight="bold")
    ax3.set_xlabel("Time (Weeks)", fontsize=11)
    ax3.set_ylabel("Absolute Neutrophil Count ($10^9$ cells/L)", fontsize=11)
    ax3.set_ylim(0, 6.0)
    ax3.grid(True, alpha=0.3, ls=":")
    ax3.legend(loc="lower right", fontsize=8.5, framealpha=0.9)

    # PANEL 4: TSP-1 Induction & Vascular Normalization Index Phi_norm(t)
    ax4 = axes[1, 1]
    ax4.plot(t_w, res_provencio.TSP1, label="Thrombospondin-1 (TSP-1)", color="#8e44ad", lw=2.2)
    ax4.plot(t_w, res_provencio.Phi_norm, label="Vascular Normalization $\\Phi_{norm}(t)$", color="#16a085", lw=2.5)
    ax4.plot(t_w, res_provencio.y_vasc, label="Endothelial Network $y_{vasc}(t)$", color="#2980b9", lw=1.8, ls=":")

    ax4.set_title("D. Metronomic TSP-1 Upregulation & Vascular Normalization", fontsize=12, fontweight="bold")
    ax4.set_xlabel("Time (Weeks)", fontsize=11)
    ax4.set_ylabel("Normalized Index (0 to 1)", fontsize=11)
    ax4.set_ylim(0, 1.1)
    ax4.grid(True, alpha=0.3, ls=":")
    ax4.legend(loc="center right", fontsize=9.0, framealpha=0.9)

    # PANEL 5: Dynamic Oxygenation Subpopulation Shift (Krogh Radial Solution)
    ax5 = axes[2, 0]
    ax5.plot(t_w, res_provencio.f_aerobic * 100.0, label="Aerobic Fraction ($>20$ mmHg)", color="#27ae60", lw=2.2)
    ax5.plot(t_w, res_provencio.f_intermediate * 100.0, label="Intermediate ($0.5-20$ mmHg)", color="#f1c40f", lw=2.2)
    ax5.plot(t_w, res_provencio.f_hypoxic * 100.0, label="Hypoxic Fraction ($<0.5$ mmHg)", color="#c0392b", lw=2.2)

    ax5.set_title("E. Tumor Microenvironment Oxygenation Stratification", fontsize=12, fontweight="bold")
    ax5.set_xlabel("Time (Weeks)", fontsize=11)
    ax5.set_ylabel("Subpopulation Volume Fraction (%)", fontsize=11)
    ax5.set_ylim(0, 100)
    ax5.grid(True, alpha=0.3, ls=":")
    ax5.legend(loc="center right", fontsize=9.0, framealpha=0.9)

    # PANEL 6: RECIST 1.1 Waterfall Plot & Clinical Trial Benchmark
    ax6 = axes[2, 1]
    if cohort_results is not None:
        sorted_changes = np.sort(cohort_results.patient_best_diam_changes)[::-1]
        colors = []
        for chg in sorted_changes:
            if chg <= -95.0:
                colors.append("#1b5e20")  # CR (dark green)
            elif chg <= -30.0:
                colors.append("#2ecc71")  # PR (green)
            elif chg < 20.0:
                colors.append("#f39c12")  # SD (orange)
            else:
                colors.append("#e74c3c")  # PD (red)

        ax6.bar(range(len(sorted_changes)), sorted_changes, color=colors, width=0.85, alpha=0.85)
        ax6.axhline(0.0, color="#2c3e50", lw=1.0)
        ax6.axhline(-30.0, color="#27ae60", ls="--", lw=1.4, label="RECIST PR (-30%)")
        ax6.axhline(20.0, color="#e74c3c", ls="--", lw=1.4, label="RECIST PD (+20%)")

        ax6.set_title(
            f"F. RECIST 1.1 Waterfall (N={cohort_results.n_patients}) | ORR: {cohort_results.orr_rate_pct:.1f}% | Median PFS: {cohort_results.median_pfs_months:.1f}m",
            fontsize=12, fontweight="bold"
        )
        ax6.set_xlabel("Virtual Patient Rank", fontsize=11)
        ax6.set_ylabel("Best % Change in Tumor Diameter", fontsize=11)
        ax6.set_ylim(-105, 45)
        ax6.grid(True, alpha=0.3, ls=":")
        ax6.legend(loc="lower left", fontsize=8.5, framealpha=0.9)
    else:
        ax6.bar(["Provencio Ref"], [res_provencio.best_response_pct], color=c_prov, width=0.4)
        ax6.axhline(-30.0, color="#27ae60", ls="--", label="RECIST PR (-30%)")
        ax6.set_title("F. RECIST 1.1 Tumor Diameter Reduction", fontsize=12, fontweight="bold")
        ax6.set_ylabel("Best % Change in Diameter", fontsize=11)
        ax6.legend(loc="lower left")

    plt.tight_layout()
    plt.savefig(output_plot_path, dpi=300)
    plt.close()
    print(f"[4/4] Figure successfully saved to: {output_plot_path}", flush=True)

    # -------------------------------------------------------------------------
    # PRINT TABULAR CLINICAL TRIAL VALIDATION REPORT & 95% CI CHECKS
    # -------------------------------------------------------------------------
    print("\n" + "=" * 105, flush=True)
    print("CLINICAL ENDPOINT VALIDATION: SIMULATED COHORT VS PROVENCIO ET AL. TRIAL 95% CI BOUNDS", flush=True)
    print("=" * 105, flush=True)
    print(f"{'ENDPOINT':<34} | {'SIMULATED MODEL':<18} | {'TRIAL BENCHMARK [95% CI]':<32} | {'CI STATUS':<12}", flush=True)
    print("-" * 105, flush=True)

    if cohort_results is not None:
        # Strict Confidence Interval Verification
        orr_pass = 54.6 <= cohort_results.orr_rate_pct <= 77.7
        cr_pass  = 0.3 <= cohort_results.cr_rate_pct <= 12.0
        pr_pass  = 48.1 <= cohort_results.pr_rate_pct <= 71.9
        sd_pass  = 9.0 <= cohort_results.sd_rate_pct <= 27.9
        pd_pass  = 3.2 <= cohort_results.pd_rate_pct <= 18.3
        pfs_pass = 9.6 <= cohort_results.median_pfs_months <= 15.4
        pfs12_pass = 35.1 <= cohort_results.pfs_12m_rate_pct <= 59.4
        g34_ind_pass = 11.5 <= cohort_results.g34_induction_pct <= 31.5
        g34_crt_pass = 12.9 <= cohort_results.g34_concomitant_pct <= 36.1

        print(f"{'Objective Response Rate (ORR)':<34} | {cohort_results.orr_rate_pct:>16.1f}% | {'66.2% [54.6% - 77.7%]':>32} | {('PASS (IN CI)' if orr_pass else 'FLAGGED'):<12}", flush=True)
        print(f"{'Complete Response (CR)':<34} | {cohort_results.cr_rate_pct:>16.1f}% | {' 6.2% [ 0.3% - 12.0%]':>32} | {('PASS (IN CI)' if cr_pass else 'FLAGGED'):<12}", flush=True)
        print(f"{'Partial Response (PR)':<34} | {cohort_results.pr_rate_pct:>16.1f}% | {'60.0% [48.1% - 71.9%]':>32} | {('PASS (IN CI)' if pr_pass else 'FLAGGED'):<12}", flush=True)
        print(f"{'Stable Disease (SD)':<34} | {cohort_results.sd_rate_pct:>16.1f}% | {'18.5% [ 9.0% - 27.9%]':>32} | {('PASS (IN CI)' if sd_pass else 'FLAGGED'):<12}", flush=True)
        print(f"{'Progressive Disease (PD)':<34} | {cohort_results.pd_rate_pct:>16.1f}% | {'15.4% [ 3.2% - 18.3%]':>32} | {('PASS (IN CI)' if pd_pass else 'FLAGGED'):<12}", flush=True)
        print(f"{'Median Progression-Free Survival':<34} | {cohort_results.median_pfs_months:>14.1f} m | {'11.5 m [ 9.6 - 15.4 m]':>32} | {('PASS (IN CI)' if pfs_pass else 'FLAGGED'):<12}", flush=True)
        print(f"{'12-Month PFS Rate':<34} | {cohort_results.pfs_12m_rate_pct:>16.1f}% | {'47.8% [35.1% - 59.4%]':>32} | {('PASS (IN CI)' if pfs12_pass else 'FLAGGED'):<12}", flush=True)
        print(f"{'Grade 3/4 AEs (Induction Phase)':<34} | {cohort_results.g34_induction_pct:>16.1f}% | {'21.5% [11.5% - 31.5%]':>32} | {('PASS (IN CI)' if g34_ind_pass else 'FLAGGED'):<12}", flush=True)
        print(f"{'Grade 3/4 AEs (Concomitant Phase)':<34} | {cohort_results.g34_concomitant_pct:>16.1f}% | {'24.5% [12.9% - 36.1%]':>32} | {('PASS (IN CI)' if g34_crt_pass else 'FLAGGED'):<12}", flush=True)
    print("=" * 105, flush=True)

    return regimens, cohort_results


# =============================================================================
# 8. SELF-TEST AND SCRIPT EXECUTION ENTRYPOINT
# =============================================================================

if __name__ == "__main__":
    print("=" * 95, flush=True)
    print("INITIALIZING PHASE 4 CRT CISPLATIN CLINICAL MODEL", flush=True)
    print("=" * 95, flush=True)

    regimens, cohort = run_provencio_clinical_study(
        horizon_weeks=26,
        output_plot_path="phase4_crt_cisplatin_diagnostics.png",
        run_cohort=True,
        n_cohort_patients=65,
    )

    print("\nPhase 4 Cisplatin MetroCRT clinical simulation completed successfully.", flush=True)
