"""
metroCRT_RT_unified_model.py
============================
Unified Pharmacokinetic / Pharmacodynamic (PK/PD) and Fractionated Radiotherapy (RT)
Coupled Mathematical Model for Metronomic Chemoradiotherapy (MetroCRT).

========================================================================================
1. MULTI-SCALE PHYSIOLOGICAL ARCHITECTURE & BIOLOGICAL MECHANISMS
========================================================================================
This module establishes a multi-scale, continuous-discrete coupled mathematical framework
integrating:
  1. Pharmacokinetics (PK):
     3-compartment linear disposition model for oral metronomic Vinorelbine with first-order
     gastrointestinal absorption and distribution lag (Variol et al., 2002).
  2. Pharmacodynamics (PD) Toxicity:
     5-compartment semi-mechanistic Friberg granulopoiesis cascade modeling bone marrow
     myelosuppression and neutropenia (Friberg et al., 2002), modified for vascular normalization.
  3. Pharmacodynamics (PD) Efficacy & Microenvironment:
     Extended tumor-angiogenesis dynamics incorporating metronomic chemotherapy-induced
     Thrombospondin-1 (TSP-1) upregulation, functional vascular normalization, dynamic
     interstitial carrying capacity (K), and decompression-mediated perfusion enhancement
     (Ciccolini et al., 2017; Jain et al., 2001, 2005; Barlesi et al., 2010).
  4. Dynamic Radiotherapy (RT) Sub-Model:
     Krogh capillary radial oxygen diffusion model stratifying tumor tissue into aerobic,
     intermediate, and radiobiologically hypoxic cellular subpopulations. Oxygen Enhancement
     Ratio (OER) equations dynamically modulate linear-quadratic (LQ) radiosensitivity parameters
     (alpha and beta) based on local pO2 (Wouters & Brown, 1997; Carlson et al., 2006).
  5. Tumor Volume Reduction Mechanics:
     Logistic growth differential equation modulated by the Proliferation Saturation Index
     (PSI = V/K). Discrete radiation fraction cell-kill is coupled exclusively to the actively
     proliferating fraction (1 - PSI) via Norton-Simon and discrete difference updates
     (Rockne et al., 2010; Poleszczuk et al., 2015; Enderling et al., 2009).

========================================================================================
2. MASTER COUPLED STATE VECTOR (16 STATE VARIABLES)
========================================================================================
  Pharmacokinetics (PK):
    y[0]  -> q_depot       : Drug mass at gastrointestinal absorption site (mg)
    y[1]  -> q_c           : Drug mass in central vascular / intravascular space (mg)
    y[2]  -> q_p2          : Drug mass in shallow peripheral tissue (mg)
    y[3]  -> q_p3          : Drug mass in deep peripheral tissue reservoir (mg)

  PD Toxicity (Friberg Granulopoiesis):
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

========================================================================================
3. MATHEMATICAL EQUATIONS SUMMARY
========================================================================================
  - Continuous Logistic Growth:
      dV/dt = lambda_growth * V * (1 - PSI) - N1 * V
      where PSI = V / K(Phi_norm)
  - TSP-1 Induction:
      dTSP1/dt = k_tsp_prod * (Cp / (Cp + EC50_tsp)) - k_tsp_deg * TSP1
  - Vascular Normalization Dynamic:
      dPhi_norm/dt = k_norm_on * TSP1 * (1 - Phi_norm) - k_norm_off * Phi_norm
                     + k_decomp * max(0, 1 - V/V0) * (1 - Phi_norm)
  - Dynamic Environmental Carrying Capacity:
      K(Phi_norm) = K0 * (1 + eta_K * Phi_norm) * y_vasc
  - Oxygen Enhancement Ratio (OER):
      OER(p) = (p * OER_m + K_m) / (p + K_m)
  - Linear-Quadratic Survival at pO2 (p):
      S(p, D) = exp( -alpha_H * OER_alpha(p) * D - beta_H * (OER_beta(p) * D)^2 )
  - Discrete RT Fraction Volume Update:
      V_postRT = V_preRT * [1 - gamma * (1 - PSI)]
      where gamma = 1 - <SF(D)>  (aggregate survival across radial pO2 distribution)
"""

from dataclasses import dataclass, field, asdict
from typing import Tuple, Optional, Dict, Any, List, Union, Callable
import sys
import numpy as np
from scipy.integrate import solve_ivp  # type: ignore
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =============================================================================
# 1. PARAMETERS & CONFIGURATION DATACLASS
# =============================================================================

@dataclass(frozen=True)
class MetroCRTRTParams:
    """
    Structured configuration container holding all physiological, pharmacokinetic,
    hematological toxicity, tumor microenvironment, vascular normalization, and
    radiosensitivity parameters for the coupled MetroCRT system.
    """
    # -------------------------------------------------------------------------
    # 1.1 Pharmacokinetic (PK) Parameters (3-Compartment Oral Vinorelbine)
    # Reference: Variol et al., Cancer Chemother Pharmacol (2002)
    # -------------------------------------------------------------------------
    F: float = 0.360            # Absolute oral bioavailability fraction (36.0%)
    ka: float = 0.481           # First-order oral absorption rate constant (1/h)
    t_lag: float = 0.15         # Absorption lag time (0.15 h = 9 minutes)
    Cl: float = 95.0            # Systemic central clearance (L/h)
    Vc: float = 22.2            # Central distribution volume (L)
    k12: float = 1.39           # Central -> Shallow peripheral rate constant (1/h)
    k21: float = 0.0337         # Shallow peripheral -> Central rate constant (1/h)
    k13: float = 2.46           # Central -> Deep peripheral rate constant (1/h)
    k31: float = 0.402          # Deep peripheral -> Central rate constant (1/h)

    # -------------------------------------------------------------------------
    # 1.2 PD Toxicity Parameters (Friberg Semi-Mechanistic Granulopoiesis)
    # Reference: Friberg et al., J Clin Oncol (2002)
    # -------------------------------------------------------------------------
    MTT: float = 120.0          # Mean Transit Time across bone marrow transit stages (hours)
    Circ0: float = 5.05         # Baseline circulating absolute neutrophil count (10^9 cells/L)
    gamma_fb: float = 0.22      # Endogenous G-CSF feedback sensitivity exponent
    Emax_tox: float = 1.0       # Maximum fractional inhibition of marrow stem proliferation
    IC50_tox_base: float = 8.0  # Base plasma concentration for 50% max myelosuppression (ng/mL)
    delta_marrow: float = 0.45  # Resistance/threshold modulation factor due to normalized delivery

    # -------------------------------------------------------------------------
    # 1.3 PD Efficacy, Tumor Dynamics & Resistance Parameters
    # Reference: Ciccolini et al., Cancer Res (2017); Barlesi et al., (2010)
    # -------------------------------------------------------------------------
    a1: float = 447.0           # Cytotoxic repair / sensitivity constant on cancer cells (1/h)
    b1: float = -2.24           # Non-linear saturation parameter for cancer cell repair
    a2: float = 0.155           # Endothelial cell damage / antiangiogenic sensitivity constant (1/h)
    b2: float = 0.0             # Non-linear saturation parameter for endothelial repair
    c1: float = 0.0             # Concentration activation threshold for tumor cytotoxicity (mg/L)
    c2: float = 0.0             # Concentration activation threshold for endothelial damage (mg/L)
    lambda_growth: float = 0.00262  # Intrinsic volumetric logistic growth rate constant (1/h)
    K0: float = 2000.0          # Baseline asymptotic carrying capacity (mm^3)
    eta_K: float = 0.35         # Fractional expansion of carrying capacity with vascular normalization
    R: float = 1.0              # Baseline endothelial renewal & vascular recovery rate (1/h)
    res: float = 0.0213         # Rate of phenotypic chemoresistance emergence
    u1: float = 1.0             # Efficacy scaling factor converting cytotoxic damage to kill rate
    u2: float = 1.0             # Efficacy scaling factor converting antiangiogenic damage to vascular decay
    V0: float = 27.1            # Baseline macroscopic tumor volume (mm^3)

    # -------------------------------------------------------------------------
    # 1.4 Thrombospondin-1 (TSP-1) & Vascular Normalization Parameters
    # Reference: Jain RK, Science (2005); Bocci et al., Cancer Res (2002)
    # -------------------------------------------------------------------------
    k_tsp_prod: float = 0.08    # Maximum rate of drug-induced TSP-1 synthesis (1/h)
    k_tsp_deg: float = 0.035    # First-order elimination/turnover rate of TSP-1 (1/h)
    EC50_tsp: float = 0.005     # Vinorelbine plasma concentration for 50% max TSP-1 induction (mg/L)
    k_norm_on: float = 0.025    # Rate of vascular normalization induction per unit TSP-1 (1/h)
    k_norm_off: float = 0.015   # Rate of vascular regression / normalization decay (1/h)
    k_decomp: float = 0.010     # Rate of vessel decompression-driven normalization (1/h)

    # -------------------------------------------------------------------------
    # 1.5 Oxygen Microenvironment & Radial Diffusion (Krogh Cylinder)
    # Reference: Krogh A, J Physiol (1919); Grimes et al., J R Soc Interface (2014)
    # -------------------------------------------------------------------------
    p_cap_base: float = 40.0    # Baseline capillary wall oxygen partial pressure pO2 (mmHg)
    eta_ox: float = 0.50        # Fractional increase in capillary pO2 with vascular normalization
    R_c: float = 5.0            # Capillary lumen radius (microns)
    R_t_base: float = 120.0     # Baseline inter-capillary diffusion radius (microns)
    eta_vessel: float = 0.60    # Fractional reduction in diffusion distance due to vessel density
    M_O2: float = 1.2e-3        # Volumetric oxygen consumption rate (mmHg / micron^2)
    D_O: float = 2.0e-3         # Oxygen tissue diffusion coefficient (micron^2 / s -> scaled)
    n_radial_bins: int = 100    # Number of spatial discretization bins across Krogh radius

    # -------------------------------------------------------------------------
    # 1.6 Radiotherapy (RT) Radiobiological Parameters (Linear-Quadratic & OER)
    # Reference: Wouters & Brown, Radiat Res (1997); Carlson et al., (2006)
    # -------------------------------------------------------------------------
    alpha_H: float = 0.12       # Linear radiosensitivity under radiobiologically hypoxic conditions (Gy^-1)
    beta_H: float = 0.015       # Quadratic radiosensitivity under radiobiologically hypoxic conditions (Gy^-2)
    OER_alpha_m: float = 2.70   # Maximum aerobic Oxygen Enhancement Ratio for alpha parameter
    OER_beta_m: float = 2.90    # Maximum aerobic Oxygen Enhancement Ratio for beta parameter
    K_m: float = 2.80           # Oxygen partial pressure at half-maximum OER (mmHg)
    p_aerobic_thresh: float = 20.0      # Aerobic subpopulation threshold (mmHg)
    p_hypoxic_thresh: float = 0.5       # Radiobiological hypoxic subpopulation threshold (mmHg)

    @property
    def k10(self) -> float:
        """First-order central elimination rate constant (1/h)."""
        return self.Cl / self.Vc

    @property
    def ktr(self) -> float:
        """Hematological transit rate constant: ktr = 4 / MTT (1/h)."""
        return 4.0 / self.MTT

    @property
    def kcirc(self) -> float:
        """Physiological elimination rate of mature neutrophils from circulation (1/h)."""
        return self.ktr

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return asdict(self)


# =============================================================================
# 2. MODULAR RADIOTHERAPY (RT) SUB-MODEL FUNCTIONS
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
      - alpha (Gy^-1): Single-track lethal misrepaired or unrepaired double-strand breaks (DSBs).
      - beta (Gy^-2) : Two-track lethal exchange-type chromosome aberrations from binary DSBs.
      - D (Gy)       : Radiation dose delivered per fraction.

    Parameters:
        Dose (float or np.ndarray): Delivered radiation dose in Gray (Gy).
        alpha (float or np.ndarray): Linear radiosensitivity parameter (Gy^-1).
        beta (float or np.ndarray): Quadratic radiosensitivity parameter (Gy^-2).

    Returns:
        float or np.ndarray: Surviving fraction of irradiated tumor cells (0 <= S <= 1).
    """
    D = np.maximum(0.0, Dose)
    exponent = -alpha * D - beta * (D ** 2)
    # Bound exponent for numerical safety
    exponent = np.clip(exponent, -50.0, 0.0)
    return np.exp(exponent)


def oxygen_enhancement_ratio(
    pO2: Union[float, np.ndarray],
    OER_m: float = 2.8,
    K_m: float = 2.8,
) -> Union[float, np.ndarray]:
    """
    Calculates the Oxygen Enhancement Ratio (OER) as a function of oxygen partial pressure (pO2):
        OER(p) = ( p * OER_m + K_m ) / ( p + K_m )

    Biological-to-Mathematical Mapping:
    -----------------------------------
      - Hypoxia reduces the chemical fixation of radiation-induced free radical DNA damage by O2.
      - As pO2 -> 0 mmHg (anoxia), OER(0) -> 1.0 (baseline hypoxic radiosensitivity).
      - As pO2 -> infinity, OER(p) -> OER_m (maximum aerobic radiosensitization factor, ~2.5 - 3.0).
      - K_m (mmHg) represents the pO2 yielding half-maximal radiosensitization.

    Parameters:
        pO2 (float or np.ndarray): Local oxygen partial pressure in mmHg.
        OER_m (float): Maximum OER under fully aerobic conditions (default: 2.8).
        K_m (float): Oxygen partial pressure at half-maximum OER (default: 2.8 mmHg).

    Returns:
        float or np.ndarray: Dimensionless Oxygen Enhancement Ratio (>= 1.0).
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
    Extended modified Linear-Quadratic model incorporating oxygen-dependent alpha and beta
    modulation based on local pO2:
        S(p) = exp( -alpha_H * [OER_alpha(p) * D] - beta_H * [OER_beta(p) * D]^2 )

    Biological-to-Mathematical Mapping:
    -----------------------------------
      - alpha_H, beta_H: Inherent radiosensitivity parameters under radiobiologically hypoxic conditions.
      - OER_alpha(p), OER_beta(p): Parameter-specific enhancement ratios reflecting differential
        oxygen dependency of single-track versus two-track chromosomal lesion fixation.

    Parameters:
        Dose (float or np.ndarray): Delivered radiation fraction dose in Gray (Gy).
        pO2 (float or np.ndarray): Oxygen tension in mmHg.
        alpha_H (float): Hypoxic linear radiosensitivity (Gy^-1).
        beta_H (float): Hypoxic quadratic radiosensitivity (Gy^-2).
        OER_alpha_m (float): Maximum aerobic OER for alpha parameter.
        OER_beta_m (float): Maximum aerobic OER for beta parameter.
        K_m (float): Oxygen half-saturation constant (mmHg).

    Returns:
        float or np.ndarray: Surviving fraction S(p).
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
    consumption_factor: float = 0.0018,
) -> np.ndarray:
    """
    Computes the radial oxygen partial pressure profile p(r) diffusing outward from a
    functional microvessel capillary according to Krogh cylinder diffusion physics:
        p(r) = max( 0.0, p_cap - consumption_factor * [ (r^2 - R_c^2) - 2 * R_t^2 * ln(r / R_c) ] )

    Biological-to-Mathematical Mapping:
    -----------------------------------
      - Capillary blood delivers oxygen at tension p_cap at vessel wall r = R_c.
      - As oxygen diffuses radially into the surrounding tumor parenchyma (R_c <= r <= R_t),
        continuous metabolic consumption by proliferating tumor cells depletes pO2.
      - In dysfunctional chaotic tumor vasculature, large inter-capillary distance R_t creates
        a profound rim of radiobiologically hypoxic cells (pO2 < 0.5 mmHg).
      - Vascular normalization increases p_cap and decreases effective diffusion distance R_t,
        re-oxygenating hypoxic tumor niches.

    Parameters:
        r_grid (np.ndarray): Radial distance array from capillary center (microns).
        p_cap (float): Oxygen tension at the capillary wall (mmHg).
        R_c (float): Capillary lumen radius (microns).
        R_t (float): Inter-capillary tissue cylinder radius (microns).
        consumption_factor (float): Scaled ratio M_O2 / (4 * D_O) governing radial drop.

    Returns:
        np.ndarray: Radial oxygen distribution p(r) in mmHg.
    """
    r_safe = np.maximum(R_c, r_grid)
    # Krogh cylinder radial solution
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
    Stratifies the virtual tumor tissue volume across radial cylindrical shells into three
    distinct radiobiological cellular subpopulations:
      1. Aerobic Subpopulation: pO2 > 20.0 mmHg (High radiosensitivity)
      2. Intermediate Subpopulation: 0.5 mmHg <= pO2 <= 20.0 mmHg (Intermediate radiosensitivity)
      3. Radiobiologically Hypoxic Subpopulation: pO2 < 0.5 mmHg (Maximal radioresistance)

    Biological-to-Mathematical Mapping:
    -----------------------------------
      - Cylindrical shell volume element: dV(r) = 2 * pi * r * dr.
      - Fraction of each subpopulation is computed by integrating cylindrical volume weights:
          f_sub = integral_{r in sub} [ r dr ] / integral [ r dr ]

    Parameters:
        pO2_array (np.ndarray): Local oxygen tension at radial points (mmHg).
        r_grid (np.ndarray): Radial distance points (microns).
        p_aerobic_thresh (float): Threshold separating aerobic from intermediate (default: 20 mmHg).
        p_hypoxic_thresh (float): Threshold defining radiobiological hypoxia (default: 0.5 mmHg).

    Returns:
        Dict[str, float]: Volume fractions for 'aerobic', 'intermediate', and 'hypoxic' subpopulations.
    """
    # Cylindrical shell differential weights: w_i = r_i * dr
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
    params: MetroCRTRTParams,
) -> Tuple[float, Dict[str, float]]:
    """
    Calculates the spatial volume-weighted aggregate surviving fraction <SF(D)> for a
    radiation fraction of dose D delivered to a tumor with vascular normalization state Phi_norm.

    Biological-to-Mathematical Mapping:
    -----------------------------------
      1. Dynamic vascular normalization adjusts capillary oxygen supply:
           p_cap = p_cap_base * (1 + eta_ox * Phi_norm)
           R_t   = R_t_base / sqrt(1 + eta_vessel * Phi_norm)
      2. Generates the radial Krogh diffusion array p(r).
      3. Evaluates modified LQ survival S(p(r), D) across all radial positions.
      4. Integrates survival weighted by cylindrical geometry to yield the aggregate tumor SF:
           <SF(D)> = integral [ S(p(r), D) * 2*pi*r dr ] / (pi * (R_t^2 - R_c^2))

    Parameters:
        Dose (float): Delivered radiation dose per fraction in Gray (Gy).
        Phi_norm (float): Current vascular normalization index (0 <= Phi_norm <= 1).
        params (MetroCRTRTParams): Model configuration parameters.

    Returns:
        Tuple[float, Dict[str, float]]: (Aggregate surviving fraction <SF>, subpopulation dictionary)
    """
    Phi_clamped = np.clip(Phi_norm, 0.0, 1.0)

    # Modulated Krogh boundary conditions
    p_cap = params.p_cap_base * (1.0 + params.eta_ox * Phi_clamped)
    R_t = params.R_t_base / np.sqrt(1.0 + params.eta_vessel * Phi_clamped)
    R_c = params.R_c

    # Radial discretization grid
    r_grid = np.linspace(R_c, R_t, params.n_radial_bins)
    pO2_profile = compute_radial_oxygen_profile(
        r_grid=r_grid,
        p_cap=p_cap,
        R_c=R_c,
        R_t=R_t,
        consumption_factor=params.M_O2 / (4.0 * params.D_O),
    )

    # Local survival array S(p(r), Dose)
    sf_local = calculate_hypoxic_lq_survival(
        Dose=Dose,
        pO2=pO2_profile,
        alpha_H=params.alpha_H,
        beta_H=params.beta_H,
        OER_alpha_m=params.OER_alpha_m,
        OER_beta_m=params.OER_beta_m,
        K_m=params.K_m,
    )

    # Cylindrical volume integration
    dr = np.gradient(r_grid)
    weights = r_grid * dr
    total_weight = np.sum(weights)

    aggregate_sf = float(np.sum(sf_local * weights) / total_weight)
    aggregate_sf = np.clip(aggregate_sf, 1e-12, 1.0)

    subpops = stratify_oxygen_subpopulations(
        pO2_array=pO2_profile,
        r_grid=r_grid,
        p_aerobic_thresh=params.p_aerobic_thresh,
        p_hypoxic_thresh=params.p_hypoxic_thresh,
    )

    return aggregate_sf, subpops


# =============================================================================
# 3. MASTER COUPLED ODE DERIVATIVE FUNCTION
# =============================================================================

def metroCRT_ode(
    t: float,
    y: np.ndarray,
    params: Union[MetroCRTRTParams, Dict[str, Any]],
) -> np.ndarray:
    """
    Evaluates continuous time derivatives dy/dt for the coupled 16-compartment MetroCRT system.

    SciPy-compliant signature: metroCRT_ode(t, y, params) -> dy/dt

    State Vector Mapping:
    ---------------------
      PK:
        y[0]  -> q_depot       : Gastrointestinal absorption depot drug mass (mg)
        y[1]  -> q_c           : Central intravascular compartment drug mass (mg)
        y[2]  -> q_p2          : Shallow peripheral tissue drug mass (mg)
        y[3]  -> q_p3          : Deep peripheral tissue drug reservoir (mg)
      PD Toxicity (Friberg Granulopoiesis Cascade):
        y[4]  -> PROL          : Proliferating bone marrow hematopoietic stem pool (10^9 cells/L)
        y[5]  -> TR1           : Non-mitotic transit maturation stage 1 (10^9 cells/L)
        y[6]  -> TR2           : Non-mitotic transit maturation stage 2 (10^9 cells/L)
        y[7]  -> TR3           : Non-mitotic transit maturation stage 3 (10^9 cells/L)
        y[8]  -> CIRC          : Systemic circulating functional neutrophils (10^9 cells/L)
      PD Efficacy & Microenvironment:
        y[9]  -> y_dam_cyto   : Accumulated cytotoxic damage in tumor cells (dimensionless)
        y[10] -> y_dam_angio  : Accumulated antiangiogenic damage in endothelial cells (dimensionless)
        y[11] -> V            : Macroscopic tumor volume (mm^3) under logistic growth
        y[12] -> y_vasc       : Baseline endothelial vascular network support (0 to 1)
        y[13] -> y_res        : Acquired phenotypic chemoresistance index
        y[14] -> TSP1         : Thrombospondin-1 expression level (normalized units)
        y[15] -> Phi_norm     : Vascular Normalization Index (0 to 1)

    Biological-to-Mathematical Mappings:
    -----------------------------------
      1. PK Disposition:
         dq_depot/dt = -ka * q_depot
         dq_c/dt     = ka * q_depot - (k10 + k12 + k13)*q_c + k21*q_p2 + k31*q_p3
         dq_p2/dt    = k12*q_c - k21*q_p2
         dq_p3/dt    = k13*q_c - k31*q_p3

      2. PK -> PD Toxicity Coupling & Vascular Normalization Threshold Shift:
         Cp_ng_ml = (q_c / Vc) * 1000.0 (ng/mL)
         IC50_eff = IC50_tox_base * (1 + delta_marrow * Phi_norm)
         Edrug    = (Emax_tox * Cp_ng_ml) / (Cp_ng_ml + IC50_eff)
         feedback = (Circ0 / CIRC)^gamma_fb
         dPROL/dt = ktr * PROL * feedback * (1 - Edrug) - ktr * PROL
         dTR1/dt  = ktr * PROL - ktr * TR1
         dTR2/dt  = ktr * TR1  - ktr * TR2
         dTR3/dt  = ktr * TR2  - ktr * TR3
         dCIRC/dt = ktr * TR3  - kcirc * CIRC

      3. PD Efficacy, TSP-1 Induction & Vascular Normalization Dynamics:
         Cp_mg_L = q_c / Vc (mg/L)
         dTSP1/dt = k_tsp_prod * (Cp_mg_L / (Cp_mg_L + EC50_tsp)) - k_tsp_deg * TSP1
         dPhi_norm/dt = k_norm_on * TSP1 * (1 - Phi_norm) - k_norm_off * Phi_norm
                        + k_decomp * max(0, 1 - V/V0) * (1 - Phi_norm)

      4. Dynamic Carrying Capacity & Logistic Tumor Growth:
         K_eff = K0 * (1 + eta_K * Phi_norm) * y_vasc
         PSI   = V / K_eff  (Proliferation Saturation Index)
         dV/dt = lambda_growth * V * (1 - PSI) - N1 * V
         where N1 = exp(-res * y_res) * u1 * y_dam_cyto

      5. Endothelial Damage & Chemoresistance:
         dy_dam_cyto/dt  = -a1 * exp(-b1 * y_dam_cyto) * y_dam_cyto + max(0, Cp_mg_L - c1)
         dy_dam_angio/dt = -a2 * exp(-b2 * y_dam_angio) * y_dam_angio + max(0, Cp_mg_L - c2)
         dy_vasc/dt      = R - (R + u2 * y_dam_angio) * y_vasc
         dy_res/dt       = max(0, Cp_mg_L - c1)

    Returns:
        np.ndarray: Length-16 derivative vector dy/dt.
    """
    # -------------------------------------------------------------------------
    # STEP 1: Unpack State Variables
    # -------------------------------------------------------------------------
    q_depot, q_c, q_p2, q_p3 = y[0], y[1], y[2], y[3]
    PROL, TR1, TR2, TR3, CIRC = y[4], y[5], y[6], y[7], y[8]
    y_dam_cyto, y_dam_angio, V, y_vasc, y_res = y[9], y[10], y[11], y[12], y[13]
    TSP1, Phi_norm = y[14], y[15]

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

        MTT = float(params.get("MTT", 120.0))
        Circ0 = float(params.get("Circ0", 5.05))
        gamma_fb = float(params.get("gamma_fb", 0.22))
        Emax_tox = float(params.get("Emax_tox", 1.0))
        IC50_tox_base = float(params.get("IC50_tox_base", 8.0))
        delta_marrow = float(params.get("delta_marrow", 0.45))
        ktr = 4.0 / MTT
        kcirc = ktr

        a1 = float(params.get("a1", 447.0))
        b1 = float(params.get("b1", -2.24))
        a2 = float(params.get("a2", 0.155))
        b2 = float(params.get("b2", 0.0))
        c1 = float(params.get("c1", 0.0))
        c2 = float(params.get("c2", 0.0))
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

        MTT = params.MTT
        Circ0 = params.Circ0
        gamma_fb = params.gamma_fb
        Emax_tox = params.Emax_tox
        IC50_tox_base = params.IC50_tox_base
        delta_marrow = params.delta_marrow
        ktr = params.ktr
        kcirc = params.kcirc

        a1 = params.a1
        b1 = params.b1
        a2 = params.a2
        b2 = params.b2
        c1 = params.c1
        c2 = params.c2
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
    # STEP 3: Pharmacokinetic (PK) Differential Equations
    # -------------------------------------------------------------------------
    q_depot_safe = max(0.0, q_depot)
    q_c_safe     = max(0.0, q_c)
    q_p2_safe    = max(0.0, q_p2)
    q_p3_safe    = max(0.0, q_p3)

    # 1. Oral absorption depot derivative
    dq_depot_dt = -ka * q_depot_safe

    # 2. Central vascular compartment mass derivative
    dq_c_dt = ka * q_depot_safe - (k10 + k12 + k13) * q_c_safe + k21 * q_p2_safe + k31 * q_p3_safe

    # 3. Shallow peripheral tissue compartment mass derivative
    dq_p2_dt = k12 * q_c_safe - k21 * q_p2_safe

    # 4. Deep peripheral tissue reservoir mass derivative
    dq_p3_dt = k13 * q_c_safe - k31 * q_p3_safe

    # Concentration conversions
    Cp_ng_ml = (q_c_safe / Vc) * 1000.0  # ng/mL for hematological toxicity
    Cp_mg_L  = q_c_safe / Vc             # mg/L for tumor cytotoxicity and TSP-1 induction

    # -------------------------------------------------------------------------
    # STEP 4: Thrombospondin-1 (TSP-1) & Vascular Normalization Dynamics
    # -------------------------------------------------------------------------
    TSP1_safe = max(0.0, TSP1)
    Phi_norm_safe = np.clip(Phi_norm, 0.0, 1.0)
    V_safe = max(1e-12, V)

    # Metronomic exposure induces antiangiogenic TSP-1 expression
    drive_tsp = Cp_mg_L / (Cp_mg_L + EC50_tsp) if Cp_mg_L > 0 else 0.0
    dTSP1_dt = k_tsp_prod * drive_tsp - k_tsp_deg * TSP1_safe

    # Vascular decompression effect: as tumor volume decreases relative to V0,
    # interstitial pressure drops, restoring vessel lumen patency
    decompression_drive = max(0.0, 1.0 - (V_safe / V0))

    # Vascular normalization ODE
    dPhi_norm_dt = (
        k_norm_on * TSP1_safe * (1.0 - Phi_norm_safe)
        - k_norm_off * Phi_norm_safe
        + k_decomp * decompression_drive * (1.0 - Phi_norm_safe)
    )

    # -------------------------------------------------------------------------
    # STEP 5: PD Toxicity (Friberg Granulopoiesis with Vascular Modulation)
    # -------------------------------------------------------------------------
    CIRC_safe = max(1e-12, CIRC)
    PROL_safe = max(0.0, PROL)
    TR1_safe  = max(0.0, TR1)
    TR2_safe  = max(0.0, TR2)
    TR3_safe  = max(0.0, TR3)

    # Endogenous G-CSF feedback amplification loop
    feedback = (Circ0 / CIRC_safe) ** gamma_fb

    # Normalized vasculature alters systemic drug delivery / reduces marrow off-target toxicity
    # modifying the effective IC50 threshold
    IC50_eff = IC50_tox_base * (1.0 + delta_marrow * Phi_norm_safe)
    Edrug = (Emax_tox * Cp_ng_ml) / (Cp_ng_ml + IC50_eff)

    # Proliferating pool rate of change
    dPROL_dt = ktr * PROL_safe * feedback * (1.0 - Edrug) - ktr * PROL_safe

    # Maturation transit chain rates of change
    dTR1_dt = ktr * PROL_safe - ktr * TR1_safe
    dTR2_dt = ktr * TR1_safe  - ktr * TR2_safe
    dTR3_dt = ktr * TR2_safe  - ktr * TR3_safe

    # Circulating functional neutrophil rate of change
    dCIRC_dt = ktr * TR3_safe - kcirc * CIRC_safe

    # -------------------------------------------------------------------------
    # STEP 6: PD Efficacy & Microenvironment Growth Equations
    # -------------------------------------------------------------------------
    y_dam_cyto_safe  = max(0.0, y_dam_cyto)
    y_dam_angio_safe = max(0.0, y_dam_angio)
    y_vasc_safe      = np.clip(y_vasc, 0.0, 1.0)
    y_res_safe       = max(0.0, y_res)

    drive_cyto  = max(0.0, Cp_mg_L - c1)
    drive_angio = max(0.0, Cp_mg_L - c2)

    # Cytotoxic damage on tumor cells
    cancer_repair_exponent = np.clip(-b1 * y_dam_cyto_safe, -20.0, 20.0)
    dy_dam_cyto_dt = -a1 * np.exp(cancer_repair_exponent) * y_dam_cyto_safe + drive_cyto

    # Antiangiogenic damage on endothelial cells
    endo_repair_exponent = np.clip(-b2 * y_dam_angio_safe, -20.0, 20.0)
    dy_dam_angio_dt = -a2 * np.exp(endo_repair_exponent) * y_dam_angio_safe + drive_angio

    # Resistance-dampened cytotoxic kill rate
    resistance_factor = np.exp(-res * np.clip(y_res_safe, 0.0, 50.0))
    N1 = resistance_factor * u1 * y_dam_cyto_safe
    N2 = u2 * y_dam_angio_safe

    # Dynamic Environmental Carrying Capacity modulated by vascular normalization & density
    K_eff = K0 * (1.0 + eta_K * Phi_norm_safe) * y_vasc_safe
    K_eff = max(10.0, K_eff)

    # Proliferation Saturation Index (PSI = V / K_eff)
    PSI = np.clip(V_safe / K_eff, 0.0, 1.0)

    # Continuous Logistic Tumor Growth:
    # dV/dt = lambda_growth * V * (1 - PSI) - N1 * V
    # Note: actively proliferating fraction is (1 - PSI), which is susceptible to continuous cytotoxic kill
    dV_dt = lambda_growth * V_safe * (1.0 - PSI) - N1 * V_safe

    # Endothelial vascular network renewal & decay
    dy_vasc_dt = R - (R + N2) * y_vasc_safe

    # Chemoresistance emergence driven by cytotoxic exposure
    dy_res_dt = drive_cyto

    # -------------------------------------------------------------------------
    # STEP 7: Pack and Return Full Derivative Vector
    # -------------------------------------------------------------------------
    return np.array([
        dq_depot_dt, dq_c_dt, dq_p2_dt, dq_p3_dt,
        dPROL_dt, dTR1_dt, dTR2_dt, dTR3_dt, dCIRC_dt,
        dy_dam_cyto_dt, dy_dam_angio_dt, dV_dt, dy_vasc_dt, dy_res_dt,
        dTSP1_dt, dPhi_norm_dt
    ], dtype=float)


# =============================================================================
# 4. DISCRETE DOSING & RADIOTHERAPY FRACTIONATION SCHEDULING
# =============================================================================

@dataclass
class ChemoDosingEvent:
    """Represents a single oral chemotherapy administration event."""
    time_hours: float       # Time of oral dose in hours
    dose_mg: float          # Nominal dose in mg
    label: str = "Chemo"    # Label (e.g., 'TEMPO_50mg')


@dataclass
class RTFractionEvent:
    """Represents a discrete radiotherapy fraction delivery event."""
    time_hours: float       # Time of radiation beam delivery in hours
    dose_Gy: float          # Dose delivered per fraction (Gy)
    label: str = "RT"       # Label (e.g., 'Fraction_2Gy')


def generate_metro_barbolosi_chemo_schedule(
    horizon_weeks: int = 26,
) -> List[ChemoDosingEvent]:
    """
    Generates the Barbolosi / OVTP metronomic chemotherapy schedule:
      - Day 1 (0 h):   60 mg
      - Day 2 (24 h):  30 mg
      - Day 4 (72 h):  60 mg
    Weekly total = 150 mg/week repeated for horizon_weeks.
    """
    events = []
    for week in range(horizon_weeks):
        t_base = week * 168.0
        events.append(ChemoDosingEvent(time_hours=t_base + 0.0,  dose_mg=60.0, label=f"W{week+1}_D1_60mg"))
        events.append(ChemoDosingEvent(time_hours=t_base + 24.0, dose_mg=30.0, label=f"W{week+1}_D2_30mg"))
        events.append(ChemoDosingEvent(time_hours=t_base + 72.0, dose_mg=60.0, label=f"W{week+1}_D4_60mg"))
    return sorted(events, key=lambda e: e.time_hours)


def generate_metro_tempo_chemo_schedule(
    horizon_weeks: int = 26,
) -> List[ChemoDosingEvent]:
    """
    Generates the TEMPO LUNG metronomic chemotherapy schedule (Barlesi et al., 2010):
      - Day 1 (0 h):   50 mg
      - Day 3 (48 h):  50 mg
      - Day 5 (96 h):  50 mg
    Weekly total = 150 mg/week repeated for horizon_weeks.
    """
    events = []
    for week in range(horizon_weeks):
        t_base = week * 168.0
        events.append(ChemoDosingEvent(time_hours=t_base + 0.0,  dose_mg=50.0, label=f"W{week+1}_D1_50mg"))
        events.append(ChemoDosingEvent(time_hours=t_base + 48.0, dose_mg=50.0, label=f"W{week+1}_D3_50mg"))
        events.append(ChemoDosingEvent(time_hours=t_base + 96.0, dose_mg=50.0, label=f"W{week+1}_D5_50mg"))
    return sorted(events, key=lambda e: e.time_hours)


def generate_standard_rt_schedule(
    start_hour: float = 0.0,
    n_weeks: int = 6,
    dose_per_fraction_Gy: float = 2.0,
) -> List[RTFractionEvent]:
    """
    Generates a standard fractionated radiotherapy schedule:
      - 2.0 Gy per fraction delivered Monday through Friday (5 days/week) for 6 weeks.
      - Total cumulative dose = 30 fractions * 2.0 Gy = 60.0 Gy.
    """
    events = []
    for week in range(n_weeks):
        w_base = start_hour + week * 168.0
        for day in range(5):  # Mon-Fri
            t_frac = w_base + day * 24.0 + 8.0  # Morning delivery at 8:00 AM (t + 8h)
            events.append(RTFractionEvent(
                time_hours=t_frac,
                dose_Gy=dose_per_fraction_Gy,
                label=f"W{week+1}_D{day+1}_{dose_per_fraction_Gy}Gy"
            ))
    return sorted(events, key=lambda e: e.time_hours)


def generate_hypofractionated_rt_schedule(
    start_hour: float = 0.0,
    n_fractions: int = 5,
    dose_per_fraction_Gy: float = 6.0,
    interval_hours: float = 48.0,
) -> List[RTFractionEvent]:
    """
    Generates a hypofractionated / SBRT schedule:
      - E.g., 6.0 Gy x 5 fractions every 48 hours (Total = 30 Gy).
    """
    events = []
    for i in range(n_fractions):
        t_frac = start_hour + i * interval_hours + 8.0
        events.append(RTFractionEvent(
            time_hours=t_frac,
            dose_Gy=dose_per_fraction_Gy,
            label=f"Frac{i+1}_{dose_per_fraction_Gy}Gy"
        ))
    return sorted(events, key=lambda e: e.time_hours)


# =============================================================================
# 5. COUPLED CONTINUOUS-DISCRETE SOLVER WITH PSI VOLUME REDUCTION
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
    PROL: np.ndarray
    TR1: np.ndarray
    TR2: np.ndarray
    TR3: np.ndarray
    CIRC: np.ndarray
    y_dam_cyto: np.ndarray
    y_dam_angio: np.ndarray
    tumor_volume_V: np.ndarray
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


def simulate_metroCRT_trajectory(
    params: MetroCRTRTParams,
    chemo_schedule: Optional[List[ChemoDosingEvent]] = None,
    rt_schedule: Optional[List[RTFractionEvent]] = None,
    horizon_hours: float = 4368.0,  # 26 weeks = 182 days
    solver_method: str = "LSODA",
    rtol: float = 1e-4,
    atol: float = 1e-6,
) -> SimulationResults:
    """
    Simulates the fully coupled continuous-discrete MetroCRT trajectory.

    Piecewise Continuous Integration & Discrete Radiation Mechanics:
    -----------------------------------------------------------------
      1. Identifies all discrete transition timestamps (chemo oral dosing and RT beam deliveries).
      2. Between boundaries, continuous differential equations are integrated via `solve_ivp`.
      3. At oral chemo dose time t_k:
           q_depot += F * dose_mg
      4. At RT fraction time t_j:
           - Computes radial oxygen distribution p(r) given current vascular normalization Phi_norm.
           - Calculates aggregate surviving fraction <SF(d)>.
           - Defines radiation volumetric cell-kill: gamma = 1 - <SF(d)>.
           - Evaluates Proliferation Saturation Index: PSI = V / K_eff.
           - Applies discrete Norton-Simon volume reduction update:
               V_postRT = V_preRT * [ 1 - gamma * (1 - PSI) ]
      5. Resumes ODE integration from updated post-fraction state vector.

    Parameters:
        params (MetroCRTRTParams): Model configuration parameters.
        chemo_schedule (List[ChemoDosingEvent], optional): Planned chemotherapy events.
        rt_schedule (List[RTFractionEvent], optional): Planned radiotherapy fraction events.
        horizon_hours (float): Total simulation horizon in hours.
        solver_method (str): ODE integration method (default: 'LSODA').
        rtol (float): Relative solver tolerance.
        atol (float): Absolute solver tolerance.

    Returns:
        SimulationResults: High-resolution longitudinal outputs and radiobiological diagnostics.
    """
    if chemo_schedule is None:
        chemo_schedule = []
    if rt_schedule is None:
        rt_schedule = []

    # Map dosing events by timestamp
    chemo_by_time: Dict[float, float] = {}
    for c in chemo_schedule:
        if 0.0 <= c.time_hours < horizon_hours:
            chemo_by_time[c.time_hours] = chemo_by_time.get(c.time_hours, 0.0) + c.dose_mg

    rt_by_time: Dict[float, float] = {}
    for r in rt_schedule:
        if 0.0 <= r.time_hours < horizon_hours:
            rt_by_time[r.time_hours] = rt_by_time.get(r.time_hours, 0.0) + r.dose_Gy

    # Collect and sort all discrete jump boundaries
    all_boundaries = sorted(list(set([0.0] + list(chemo_by_time.keys()) + list(rt_by_time.keys()) + [horizon_hours])))

    # Initial state vector at t = 0
    # y = [q_depot, q_c, q_p2, q_p3, PROL, TR1, TR2, TR3, CIRC,
    #      y_dam_cyto, y_dam_angio, V, y_vasc, y_res, TSP1, Phi_norm]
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
        params.V0,          # V = baseline tumor volume (mm^3)
        1.0,                # y_vasc = 1.0 (intact baseline vascular support)
        0.0,                # y_res = 0.0 (no baseline resistance)
        0.0,                # TSP1 = 0.0 (baseline normal level)
        0.0                 # Phi_norm = 0.0 (baseline untreated abnormal tumor vasculature)
    ], dtype=float)

    all_t: List[np.ndarray] = []
    all_y: List[np.ndarray] = []
    rt_fraction_times: List[float] = []
    rt_fraction_kills: List[float] = []

    for i in range(len(all_boundaries) - 1):
        t_start = all_boundaries[i]
        t_end = all_boundaries[i + 1]

        if t_end <= t_start:
            continue

        # ---------------------------------------------------------------------
        # Event 1: Apply oral chemotherapy dose ingestion at t_start
        # ---------------------------------------------------------------------
        if t_start in chemo_by_time:
            dose_val = chemo_by_time[t_start]
            y_current[0] += params.F * dose_val

        # ---------------------------------------------------------------------
        # Event 2: Apply discrete Radiotherapy (RT) Fraction at t_start
        # ---------------------------------------------------------------------
        if t_start in rt_by_time:
            dose_Gy = rt_by_time[t_start]
            current_V = y_current[11]
            current_y_vasc = np.clip(y_current[12], 0.0, 1.0)
            current_Phi_norm = np.clip(y_current[15], 0.0, 1.0)

            # 1. Compute aggregate tumor survival fraction across radial pO2 distribution
            agg_sf, _ = compute_aggregate_tumor_sf(
                Dose=dose_Gy,
                Phi_norm=current_Phi_norm,
                params=params,
            )

            # 2. Volumetric cell-kill term: gamma = 1 - SF(d)
            gamma_kill = 1.0 - agg_sf

            # 3. Dynamic Carrying Capacity & Proliferation Saturation Index (PSI = V / K_eff)
            K_eff = params.K0 * (1.0 + params.eta_K * current_Phi_norm) * current_y_vasc
            K_eff = max(10.0, K_eff)
            PSI = np.clip(current_V / K_eff, 0.0, 1.0)

            # 4. Apply discrete volume update equation:
            #    V_postRT = V_preRT * [ 1 - gamma * (1 - PSI) ]
            #    Only the proliferating cell fraction (1 - PSI) is killed by radiation
            proliferating_fraction = 1.0 - PSI
            v_post = current_V * (1.0 - gamma_kill * proliferating_fraction)
            y_current[11] = max(1e-6, v_post)

            rt_fraction_times.append(t_start)
            rt_fraction_kills.append(gamma_kill * proliferating_fraction)

        # ---------------------------------------------------------------------
        # Continuous ODE Integration across [t_start, t_end]
        # ---------------------------------------------------------------------
        sol = solve_ivp(
            fun=lambda t, y: metroCRT_ode(t, y, params),
            t_span=(t_start, t_end),
            y0=y_current,
            method=solver_method,
            rtol=rtol,
            atol=atol,
        )

        if not sol.success:
            # Fallback to Radau algorithm if local stiffness occurs
            sol = solve_ivp(
                fun=lambda t, y: metroCRT_ode(t, y, params),
                t_span=(t_start, t_end),
                y0=y_current,
                method="Radau",
                rtol=rtol * 10,
                atol=atol * 10,
            )

        if len(all_t) > 0:
            all_t.append(sol.t[1:])
            all_y.append(sol.y[:, 1:])
        else:
            all_t.append(sol.t)
            all_y.append(sol.y)

        # Advance state vector
        y_current = sol.y[:, -1].copy()

    # Concatenate piecewise solutions
    t_full = np.concatenate(all_t)
    y_full = np.concatenate(all_y, axis=1)

    # Standard daily evaluation grid (every 24 hours)
    t_daily = np.arange(0.0, horizon_hours + 1.0, 24.0)
    daily_y = np.zeros((16, len(t_daily)))
    for c in range(16):
        daily_y[c, :] = np.interp(t_daily, t_full, y_full[c, :])

    # Compute daily diagnostic metrics
    V_traj = daily_y[11, :]
    y_vasc_traj = np.clip(daily_y[12, :], 0.0, 1.0)
    Phi_norm_traj = np.clip(daily_y[15, :], 0.0, 1.0)

    K_eff_traj = params.K0 * (1.0 + params.eta_K * Phi_norm_traj) * y_vasc_traj
    PSI_traj = np.clip(V_traj / np.maximum(10.0, K_eff_traj), 0.0, 1.0)

    # Compute daily oxygen subpopulation stratification
    f_aero = np.zeros(len(t_daily))
    f_inter = np.zeros(len(t_daily))
    f_hypo = np.zeros(len(t_daily))
    mean_pO2_arr = np.zeros(len(t_daily))

    for k in range(len(t_daily)):
        _, subpops = compute_aggregate_tumor_sf(Dose=0.0, Phi_norm=Phi_norm_traj[k], params=params)
        f_aero[k] = subpops["aerobic"]
        f_inter[k] = subpops["intermediate"]
        f_hypo[k] = subpops["hypoxic"]
        mean_pO2_arr[k] = subpops["mean_pO2"]

    circ_traj = daily_y[8, :]
    nadir_neutrophil = float(np.min(circ_traj))
    grade3_4_neutropenia = nadir_neutrophil < 1.0  # CTCAE v5.0 Grade 3/4 threshold (< 1.0 x 10^9 cells/L)

    min_vol = float(np.min(V_traj))
    best_response_pct = float(((min_vol - params.V0) / params.V0) * 100.0)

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
        PROL=daily_y[4, :],
        TR1=daily_y[5, :],
        TR2=daily_y[6, :],
        TR3=daily_y[7, :],
        CIRC=circ_traj,
        y_dam_cyto=daily_y[9, :],
        y_dam_angio=daily_y[10, :],
        tumor_volume_V=V_traj,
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
        best_response_pct=best_response_pct,
    )


# =============================================================================
# 6. COMPREHENSIVE MULTI-REGIMEN COMPARATIVE SIMULATION & DIAGNOSTIC PLOTS
# =============================================================================

def run_multiregimen_comparison(
    horizon_weeks: int = 26,
    output_plot_path: str = "metroCRT_unified_diagnostics.png",
) -> Dict[str, SimulationResults]:
    """
    Executes a head-to-head comparative simulation study evaluating 5 distinct clinical protocols:
      1. Untreated Control: Natural tumor growth under logistic dynamics.
      2. Metronomic Chemo Alone: TEMPO LUNG (50 mg D1, D3, D5 weekly).
      3. Radiotherapy Alone: Standard 60 Gy (2 Gy x 30 fractions over 6 weeks).
      4. Standard CRT (Non-Sensitized): RT + Chemo without vascular normalization benefit.
      5. Concurrent MetroCRT: Full coupled model with TSP-1 vascular normalization & OER radiosensitization.

    Generates a 6-panel publication-grade diagnostic figure.
    """
    params_default = MetroCRTRTParams()
    horizon_hours = horizon_weeks * 168.0

    # 1. Chemo Schedules
    tempo_chemo = generate_metro_tempo_chemo_schedule(horizon_weeks=horizon_weeks)

    # 2. RT Schedules
    standard_rt = generate_standard_rt_schedule(start_hour=0.0, n_weeks=6, dose_per_fraction_Gy=2.0)

    print("=" * 80)
    print("RUNNING MULTI-REGIMEN METROCRT SIMULATION STUDY")
    print("=" * 80)

    # Regimen 1: Control
    print("[1/5] Simulating Untreated Control...")
    res_control = simulate_metroCRT_trajectory(
        params=params_default,
        chemo_schedule=[],
        rt_schedule=[],
        horizon_hours=horizon_hours,
    )

    # Regimen 2: Metronomic Chemo Alone
    print("[2/5] Simulating Metronomic Chemo Alone (TEMPO LUNG 50mg D1,D3,D5)...")
    res_chemo = simulate_metroCRT_trajectory(
        params=params_default,
        chemo_schedule=tempo_chemo,
        rt_schedule=[],
        horizon_hours=horizon_hours,
    )

    # Regimen 3: Radiotherapy Alone
    print("[3/5] Simulating Radiotherapy Alone (60 Gy in 30 fractions)...")
    res_rt = simulate_metroCRT_trajectory(
        params=params_default,
        chemo_schedule=[],
        rt_schedule=standard_rt,
        horizon_hours=horizon_hours,
    )

    # Regimen 4: Concurrent MetroCRT (Full Unified Model)
    print("[4/5] Simulating Concurrent MetroCRT with Vascular Radiosensitization...")
    res_metrocrt = simulate_metroCRT_trajectory(
        params=params_default,
        chemo_schedule=tempo_chemo,
        rt_schedule=standard_rt,
        horizon_hours=horizon_hours,
    )

    # Regimen 5: Standard Chemo (Barbolosi OVTP Schedule) + RT
    barbolosi_chemo = generate_metro_barbolosi_chemo_schedule(horizon_weeks=horizon_weeks)
    print("[5/5] Simulating MetroCRT (Barbolosi 60-30-60mg) + RT...")
    res_barbolosi_rt = simulate_metroCRT_trajectory(
        params=params_default,
        chemo_schedule=barbolosi_chemo,
        rt_schedule=standard_rt,
        horizon_hours=horizon_hours,
    )

    results = {
        "Control": res_control,
        "Metro_Chemo_Alone": res_chemo,
        "RT_Alone": res_rt,
        "MetroCRT_TEMPO": res_metrocrt,
        "MetroCRT_Barbolosi": res_barbolosi_rt,
    }

    # -------------------------------------------------------------------------
    # GENERATE 6-PANEL PUBLICATION-GRADE DIAGNOSTIC FIGURE
    # -------------------------------------------------------------------------
    print("\nGenerating 6-Panel Diagnostic Figure...")
    fig, axes = plt.subplots(3, 2, figsize=(16, 15), dpi=300)
    plt.subplots_adjust(hspace=0.35, wspace=0.25)

    # Color Palette
    c_ctrl = "#7f8c8d"
    c_chemo = "#e67e22"
    c_rt = "#3498db"
    c_mcrt = "#2ecc71"
    c_barb = "#9b59b6"

    # -------------------------------------------------------------------------
    # PANEL 1: Tumor Volume Trajectories V(t)
    # -------------------------------------------------------------------------
    ax1 = axes[0, 0]
    t_w = res_control.time_weeks
    ax1.plot(t_w, res_control.tumor_volume_V, label="Untreated Control", color=c_ctrl, lw=2.0, ls="--")
    ax1.plot(t_w, res_chemo.tumor_volume_V, label="Metro Chemo Alone (TEMPO)", color=c_chemo, lw=2.2)
    ax1.plot(t_w, res_rt.tumor_volume_V, label="RT Alone (60 Gy / 30 fx)", color=c_rt, lw=2.2)
    ax1.plot(t_w, res_metrocrt.tumor_volume_V, label="Concurrent MetroCRT (TEMPO+RT)", color=c_mcrt, lw=2.8)
    ax1.plot(t_w, res_barbolosi_rt.tumor_volume_V, label="MetroCRT (Barbolosi+RT)", color=c_barb, lw=2.2, ls="-.")

    # Highlight RT window (weeks 0 to 6)
    ax1.axvspan(0, 6, color="#3498db", alpha=0.10, label="RT Treatment Window (60 Gy)")
    ax1.set_title("A. Longitudinal Tumor Volume Dynamics $V(t)$", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Time (Weeks)", fontsize=11)
    ax1.set_ylabel("Tumor Volume ($mm^3$)", fontsize=11)
    ax1.set_ylim(0, max(res_control.tumor_volume_V) * 1.05)
    ax1.grid(True, alpha=0.3, ls=":")
    ax1.legend(loc="upper left", fontsize=8.5, framealpha=0.9)

    # -------------------------------------------------------------------------
    # PANEL 2: Hematological Toxicity - Circulating Neutrophils CIRC(t)
    # -------------------------------------------------------------------------
    ax2 = axes[0, 1]
    ax2.plot(t_w, res_control.CIRC, label="Control", color=c_ctrl, lw=1.5, ls="--")
    ax2.plot(t_w, res_chemo.CIRC, label="Metro Chemo (TEMPO)", color=c_chemo, lw=2.0)
    ax2.plot(t_w, res_metrocrt.CIRC, label="Concurrent MetroCRT", color=c_mcrt, lw=2.2)

    # CTCAE v5.0 Toxicity Reference Thresholds
    ax2.axhline(1.5, color="#f39c12", ls="--", lw=1.2, label="Grade 2 Neutropenia ($<1.5 \\times 10^9$/L)")
    ax2.axhline(1.0, color="#e74c3c", ls="--", lw=1.4, label="Grade 3/4 Neutropenia ($<1.0 \\times 10^9$/L)")
    ax2.axhline(0.5, color="#c0392b", ls=":", lw=1.2, label="Grade 4 Neutropenia ($<0.5 \\times 10^9$/L)")

    ax2.set_title("B. Friberg Myelosuppression: Neutrophil Count $\\text{CIRC}(t)$", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Time (Weeks)", fontsize=11)
    ax2.set_ylabel("Absolute Neutrophil Count ($10^9$ cells/L)", fontsize=11)
    ax2.set_ylim(0, 6.0)
    ax2.grid(True, alpha=0.3, ls=":")
    ax2.legend(loc="lower right", fontsize=8.5, framealpha=0.9)

    # -------------------------------------------------------------------------
    # PANEL 3: TSP-1 Upregulation & Vascular Normalization Index Phi_norm(t)
    # -------------------------------------------------------------------------
    ax3 = axes[1, 0]
    ax3.plot(t_w, res_metrocrt.TSP1, label="Thrombospondin-1 (TSP-1)", color="#8e44ad", lw=2.2)
    ax3.plot(t_w, res_metrocrt.Phi_norm, label="Vascular Normalization Index $\\Phi_{norm}(t)$", color="#16a085", lw=2.5)
    ax3.plot(t_w, res_metrocrt.y_vasc, label="Endothelial Density $y_{vasc}(t)$", color="#2980b9", lw=1.8, ls=":")

    ax3.set_title("C. Metronomic TSP-1 & Vascular Normalization Dynamics", fontsize=12, fontweight="bold")
    ax3.set_xlabel("Time (Weeks)", fontsize=11)
    ax3.set_ylabel("Normalized Index (0 to 1)", fontsize=11)
    ax3.set_ylim(0, 1.1)
    ax3.grid(True, alpha=0.3, ls=":")
    ax3.legend(loc="center right", fontsize=9.0, framealpha=0.9)

    # -------------------------------------------------------------------------
    # PANEL 4: Dynamic Oxygenation & Subpopulation Stratification
    # -------------------------------------------------------------------------
    ax4 = axes[1, 1]
    ax4.plot(t_w, res_metrocrt.f_aerobic * 100.0, label="Aerobic Fraction ($>20$ mmHg)", color="#27ae60", lw=2.2)
    ax4.plot(t_w, res_metrocrt.f_intermediate * 100.0, label="Intermediate Fraction ($0.5-20$ mmHg)", color="#f1c40f", lw=2.2)
    ax4.plot(t_w, res_metrocrt.f_hypoxic * 100.0, label="Hypoxic Fraction ($<0.5$ mmHg)", color="#c0392b", lw=2.2)

    ax4.set_title("D. Tumor Subpopulation Oxygenation Shift under MetroCRT", fontsize=12, fontweight="bold")
    ax4.set_xlabel("Time (Weeks)", fontsize=11)
    ax4.set_ylabel("Subpopulation Fraction (%)", fontsize=11)
    ax4.set_ylim(0, 100)
    ax4.grid(True, alpha=0.3, ls=":")
    ax4.legend(loc="center right", fontsize=9.0, framealpha=0.9)

    # -------------------------------------------------------------------------
    # PANEL 5: Krogh Cylinder Radial Oxygen Diffusion Profile p(r)
    # -------------------------------------------------------------------------
    ax5 = axes[2, 0]
    r_test = np.linspace(params_default.R_c, params_default.R_t_base, 200)

    # Evaluate profiles for untreated (Phi=0), partially normalized (Phi=0.5), and normalized (Phi=1.0)
    p_norm0 = compute_radial_oxygen_profile(
        r_grid=r_test,
        p_cap=params_default.p_cap_base * (1.0 + params_default.eta_ox * 0.0),
        R_c=params_default.R_c,
        R_t=params_default.R_t_base / np.sqrt(1.0 + params_default.eta_vessel * 0.0),
        consumption_factor=params_default.M_O2 / (4.0 * params_default.D_O),
    )
    p_norm50 = compute_radial_oxygen_profile(
        r_grid=r_test,
        p_cap=params_default.p_cap_base * (1.0 + params_default.eta_ox * 0.5),
        R_c=params_default.R_c,
        R_t=params_default.R_t_base / np.sqrt(1.0 + params_default.eta_vessel * 0.5),
        consumption_factor=params_default.M_O2 / (4.0 * params_default.D_O),
    )
    p_norm100 = compute_radial_oxygen_profile(
        r_grid=r_test,
        p_cap=params_default.p_cap_base * (1.0 + params_default.eta_ox * 1.0),
        R_c=params_default.R_c,
        R_t=params_default.R_t_base / np.sqrt(1.0 + params_default.eta_vessel * 1.0),
        consumption_factor=params_default.M_O2 / (4.0 * params_default.D_O),
    )

    ax5.plot(r_test, p_norm0, label="Untreated Dysfunctional ($\\Phi_{norm}=0.0$)", color="#c0392b", lw=2.2)
    ax5.plot(r_test, p_norm50, label="Partial Normalization ($\\Phi_{norm}=0.5$)", color="#e67e22", lw=2.2)
    ax5.plot(r_test, p_norm100, label="Full Normalization ($\\Phi_{norm}=1.0$)", color="#27ae60", lw=2.2)

    ax5.axhline(20.0, color="#27ae60", ls="--", lw=1.2, alpha=0.7, label="Aerobic Boundary (20 mmHg)")
    ax5.axhline(0.5, color="#c0392b", ls="--", lw=1.2, alpha=0.7, label="Radiobiological Hypoxia (0.5 mmHg)")

    ax5.set_title("E. Krogh Radial Capillary Oxygen Diffusion $p(r)$", fontsize=12, fontweight="bold")
    ax5.set_xlabel("Radial Distance from Capillary Center $r$ ($\\mu m$)", fontsize=11)
    ax5.set_ylabel("Oxygen Tension $pO_2$ (mmHg)", fontsize=11)
    ax5.set_ylim(0, 65)
    ax5.grid(True, alpha=0.3, ls=":")
    ax5.legend(loc="upper right", fontsize=8.5, framealpha=0.9)

    # -------------------------------------------------------------------------
    # PANEL 6: Linear-Quadratic Survival Curves S(D) vs Oxygenation
    # -------------------------------------------------------------------------
    ax6 = axes[2, 1]
    dose_grid = np.linspace(0.0, 10.0, 100)

    # Curves for Anoxic (0 mmHg), Hypoxic (0.5 mmHg), Intermediate (5 mmHg), and Fully Aerobic (40 mmHg)
    sf_anoxic = calculate_hypoxic_lq_survival(dose_grid, pO2=0.0, alpha_H=params_default.alpha_H, beta_H=params_default.beta_H)
    sf_hypoxic = calculate_hypoxic_lq_survival(dose_grid, pO2=0.5, alpha_H=params_default.alpha_H, beta_H=params_default.beta_H)
    sf_inter = calculate_hypoxic_lq_survival(dose_grid, pO2=5.0, alpha_H=params_default.alpha_H, beta_H=params_default.beta_H)
    sf_aerobic = calculate_hypoxic_lq_survival(dose_grid, pO2=40.0, alpha_H=params_default.alpha_H, beta_H=params_default.beta_H)

    ax6.semilogy(dose_grid, sf_anoxic, label="Anoxic ($pO_2 = 0$ mmHg, OER=1.0)", color="#2c3e50", lw=2.0)
    ax6.semilogy(dose_grid, sf_hypoxic, label="Radiobiol. Hypoxic ($pO_2 = 0.5$ mmHg)", color="#c0392b", lw=2.2)
    ax6.semilogy(dose_grid, sf_inter, label="Intermediate ($pO_2 = 5.0$ mmHg)", color="#f39c12", lw=2.2)
    ax6.semilogy(dose_grid, sf_aerobic, label="Fully Aerobic ($pO_2 = 40.0$ mmHg)", color="#27ae60", lw=2.5)

    ax6.axvline(2.0, color="#7f8c8d", ls=":", lw=1.5, label="Standard Fraction (2.0 Gy)")
    ax6.set_title("F. Oxygen-Modulated Linear-Quadratic Cell Survival $S(D)$", fontsize=12, fontweight="bold")
    ax6.set_xlabel("Radiation Dose per Fraction (Gy)", fontsize=11)
    ax6.set_ylabel("Surviving Fraction $S(D)$ (Log Scale)", fontsize=11)
    ax6.set_ylim(1e-4, 1.0)
    ax6.grid(True, alpha=0.3, ls=":", which="both")
    ax6.legend(loc="lower left", fontsize=8.5, framealpha=0.9)

    plt.tight_layout()
    plt.savefig(output_plot_path, dpi=300)
    plt.close()
    print(f"Diagnostic plot successfully generated and saved to: {output_plot_path}")

    # -------------------------------------------------------------------------
    # PRINT TABULAR CLINICAL SUMMARY METRICS
    # -------------------------------------------------------------------------
    print("\n" + "=" * 95)
    print(f"{'REGIMEN':<25} | {'MIN TUMOR (mm3)':<16} | {'BEST RESP (%)':<15} | {'NADIR ANC (10^9/L)':<20} | {'GR 3/4 TOX':<10}")
    print("-" * 95)
    for name, res in results.items():
        min_v = np.min(res.tumor_volume_V)
        tox_str = "YES" if res.grade3_4_neutropenia else "NO"
        print(f"{name:<25} | {min_v:<16.2f} | {res.best_response_pct:<15.1f}% | {res.nadir_neutrophil:<20.2f} | {tox_str:<10}")
    print("=" * 95)

    return results


# =============================================================================
# 7. SELF-TEST AND SCRIPT EXECUTION ENTRYPOINT
# =============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("INITIALIZING METROCRT COUPLED PK/PD & RADIOTHERAPY UNIFIED MODEL")
    print("=" * 80)

    # Run multi-regimen simulation and generate publication figures
    study_results = run_multiregimen_comparison(
        horizon_weeks=26,
        output_plot_path="metroCRT_unified_diagnostics.png"
    )

    print("\nModel execution completed successfully.")
