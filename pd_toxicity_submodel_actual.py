"""
pd_toxicity_submodel_actual.py
==============================
Pharmacodynamic (PD) Toxicity Sub-Model for Oral Vinorelbine.
Adapted Friberg Semi-Mechanistic Myelosuppression Model with Inter-Individual
Variability (IIV), Virtual Cohort Generation (N=35), Forward Monte Carlo Simulation,
and Hematological Toxicity Endpoint Extraction.

Biological & Pharmacodynamic Architecture:
------------------------------------------
The myelosuppression submodel reproduces the clinical granulopoiesis cascade and
its perturbation by cytotoxic vinorelbine therapy following Friberg et al. (2002)
and the TEMPO LUNG clinical trial protocol (Barlesi et al., 2010):

  1. Proliferating Stem / Progenitor Pool (PROL):
     Self-renewing, rapidly dividing bone marrow hematopoietic stem and progenitor
     cells subject to drug-induced inhibition / apoptosis governed by an Emax model:
       effNAV(t) = 1.0 - (Emax * Cp(t)) / (Cp(t) + IC50)

  2. Sequential Transit Maturation Chain (TR1 -> TR2 -> TR3):
     Three sequential unbranched transit compartments capturing the physiological
     delay as precursor cells mature through myelocytes, metamyelocytes, and band
     cells before entering systemic circulation. The mean maturation delay is:
       MTT = 4 / ktr  ==>  ktr = 4 / MTT

  3. Systemic Circulating Neutrophil Compartment (CIRC):
     Mature functional neutrophils with steady-state baseline count Circ0, eliminated
     from circulation at first-order rate constant ktr.

  4. Endogenous Cytokine Feedback Mechanism (G-CSF):
     Endogenous Granulocyte Colony-Stimulating Factor (G-CSF) feedback loop:
       Feedback(t) = (Circ0 / max(CIRC(t), 1e-12)) ** gamma
     When circulating neutrophil counts decline below baseline, cytokine production
     surges, accelerating progenitor cell proliferation to stimulate recovery.

Dosing Protocol:
----------------
Metronomic oral vinorelbine 150 mg weekly regimen (60-30-60 mg schedule):
  - Day 1 (t = 0 h):   60 mg
  - Day 2 (t = 24 h):  30 mg
  - Day 4 (t = 72 h):  60 mg
Repeated weekly over a 4-week therapeutic cycle horizon (672 hours / 28 days).

References:
  - Friberg LE, et al. Model of chemotherapy-induced myelosuppression with
    parameter consistency across drugs. J Clin Oncol. 2002;20(24):4713-4721.
  - Barlesi F, et al. Phase Ia/Ib trial of metronomic oral vinorelbine in
    non-small cell lung cancer and malignant pleural mesothelioma (TEMPO LUNG).
    Cancer Chemother Pharmacol. 2010.
  - Variol P, et al. Population pharmacokinetics of oral and intravenous
    vinorelbine in cancer patients. Eur J Clin Pharmacol. 2002;58(5):333-344.
"""

from dataclasses import dataclass, asdict
from typing import Tuple, Optional, Dict, Any, List, Union
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Safe fallback for numerical integration across NumPy versions
trapezoid = getattr(np, "trapezoid", getattr(np, "trapz", None))

# Fallback for solve_ivp if SciPy is restricted in host environment
try:
    from scipy.integrate import solve_ivp
    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False


# =============================================================================
# 1. PARAMETERS & CONFIGURATION
# =============================================================================
@dataclass(frozen=True)
class PDToxicityParams:
    """
    Structured configuration block holding all physiological constants,
    drug-specific pharmacodynamic parameters, and exposure thresholds.
    """
    # Physiological & Baseline Granulopoiesis Parameters
    MTT: float = 120.0          # Mean Transit Time (hours) [~5.0 days delay]
    Circ0: float = 5.05         # Baseline circulating neutrophil count (10^9 cells/L)
    gamma: float = 0.22         # Endogenous cytokine (G-CSF) feedback sensitivity exponent

    # Drug-Specific Pharmacodynamic Parameters (Vinorelbine)
    Emax: float = 1.0           # Maximum cytotoxic kill effect on stem pool (fixed to 1.0)
    IC50: float = 8.0           # Plasma concentration inducing 50% max myelosuppression (ng/mL)

    # Pharmacokinetic Disposition Parameters (3-Compartment Oral Vinorelbine)
    F: float = 0.360            # Absolute oral bioavailability fraction
    Cl: float = 95.0            # Systemic clearance (L/h)
    Vc: float = 22.2            # Central volume of distribution (L)
    ka: float = 0.481           # First-order absorption rate constant (1/h)
    t_lag: float = 0.15         # Absorption lag time (hours)
    k12: float = 1.39           # Central -> Shallow Peripheral rate constant (1/h)
    k21: float = 0.0337         # Shallow Peripheral -> Central rate constant (1/h)
    k13: float = 2.46           # Central -> Deep Peripheral rate constant (1/h)
    k31: float = 0.402          # Deep Peripheral -> Central rate constant (1/h)

    # Clinical Safety & Toxicological Thresholds
    auc_24h_threshold: float = 250.0  # Critical AUC0-24h safety limit (ng/mL * h)

    @property
    def ktr(self) -> float:
        """Inter-compartmental transit rate constant: ktr = 4 / MTT (1/h)."""
        return 4.0 / self.MTT

    @property
    def k10(self) -> float:
        """First-order elimination rate constant from central compartment: k10 = Cl / Vc (1/h)."""
        return self.Cl / self.Vc

    def to_dict(self) -> Dict[str, Any]:
        """Exports configuration constants as a structured dictionary."""
        return asdict(self)


# =============================================================================
# 2. ODE SYSTEM FUNCTION
# =============================================================================
def system(t: float, y: np.ndarray, params: PDToxicityParams) -> np.ndarray:
    """
    Vector-based ODE system for the coupled 3-compartment PK and Friberg PD Toxicity model.

    State Vector Architecture (y of length 9):
      PK Compartments (Drug Mass in mg):
        y[0] -> q_depot : Absorption site depot mass (mg)
        y[1] -> q_c     : Central compartment mass (mg)
        y[2] -> q_p2    : Shallow peripheral compartment mass (mg)
        y[3] -> q_p3    : Deep peripheral compartment mass (mg)
      PD Compartments (Cell Counts in 10^9 cells/L):
        y[4] -> PROL    : Bone marrow stem & proliferating progenitor pool
        y[5] -> TR1     : Transit compartment 1 (early myeloblast/promyelocyte maturation)
        y[6] -> TR2     : Transit compartment 2 (intermediate myelocyte/metamyelocyte maturation)
        y[7] -> TR3     : Transit compartment 3 (late band cell reserve pool)
        y[8] -> CIRC    : Systemic circulating functional neutrophils

    Parameters:
      t (float): Current simulation time (hours).
      y (np.ndarray): State vector [q_depot, q_c, q_p2, q_p3, PROL, TR1, TR2, TR3, CIRC].
      params (PDToxicityParams): Parameter configuration holding rate constants.

    Returns:
      np.ndarray: Vector of derivatives dy/dt.
    """
    # -------------------------------------------------------------------------
    # STEP 1: State Vector Unpacking
    # -------------------------------------------------------------------------
    q_depot, q_c, q_p2, q_p3, PROL, TR1, TR2, TR3, CIRC = y

    # -------------------------------------------------------------------------
    # STEP 2: Pharmacokinetic Disposition Rates
    # -------------------------------------------------------------------------
    # First-order oral drug absorption flux from gastrointestinal depot
    absorption_flux = params.ka * q_depot
    dq_depot_dt = -absorption_flux

    # Central vascular compartment mass balance:
    # (+ Influx from absorption + return from peripheral pools)
    # (- Elimination via systemic clearance k10 - transfer to peripheral pools k12, k13)
    dq_c_dt = (
        absorption_flux
        - (params.k10 + params.k12 + params.k13) * q_c
        + params.k21 * q_p2
        + params.k31 * q_p3
    )

    # Shallow peripheral tissue distribution dynamics
    dq_p2_dt = params.k12 * q_c - params.k21 * q_p2

    # Deep peripheral high-affinity tissue distribution dynamics
    dq_p3_dt = params.k13 * q_c - params.k31 * q_p3

    # -------------------------------------------------------------------------
    # STEP 3: Pharmacodynamic Driving Concentration & Efficacy
    # -------------------------------------------------------------------------
    # Calculate instantaneous central plasma concentration Cp in ng/mL:
    # Cp (ng/mL) = (q_c (mg) / Vc (L)) * 1000.0 (ug/mg = ng/mL equivalent)
    cp = max(0.0, float((q_c / params.Vc) * 1000.0))

    # Saturable, inhibitory Emax drug effect reducing progenitor cell survival:
    effNAV = 1.0 - (params.Emax * cp) / (cp + params.IC50)

    # -------------------------------------------------------------------------
    # STEP 4: Endogenous Cytokine (G-CSF) Feedback Amplification
    # -------------------------------------------------------------------------
    # Protect against zero/negative floating-point edge cases during deep nadirs
    circ_safe = max(CIRC, 1e-12)
    feedback = (params.Circ0 / circ_safe) ** params.gamma

    # -------------------------------------------------------------------------
    # STEP 5: Granulopoiesis Maturation Cascade Differential Equations
    # -------------------------------------------------------------------------
    # 1. Proliferating Stem & Progenitor Compartment:
    #    Net rate = hyper-proliferative influx (ktr * PROL * effNAV * feedback) - outflow (ktr * PROL)
    dPROL_dt = params.ktr * PROL * effNAV * feedback - params.ktr * PROL

    # 2. Transit Compartment 1 (Early Maturation):
    #    Rate = Inflow from PROL - Outflow to TR2
    dTR1_dt = params.ktr * (PROL - TR1)

    # 3. Transit Compartment 2 (Intermediate Maturation):
    #    Rate = Inflow from TR1 - Outflow to TR3
    dTR2_dt = params.ktr * (TR1 - TR2)

    # 4. Transit Compartment 3 (Late Bone Marrow Reserve Pool):
    #    Rate = Inflow from TR2 - Outflow into Bloodstream (CIRC)
    dTR3_dt = params.ktr * (TR2 - TR3)

    # 5. Circulating Functional Neutrophil Pool:
    #    Rate = Inflow from TR3 - Physiological Elimination (ktr * CIRC)
    dCIRC_dt = params.ktr * (TR3 - CIRC)

    return np.array(
        [dq_depot_dt, dq_c_dt, dq_p2_dt, dq_p3_dt, dPROL_dt, dTR1_dt, dTR2_dt, dTR3_dt, dCIRC_dt],
        dtype=float,
    )


# =============================================================================
# 3. VIRTUAL COHORT GENERATOR & STATISTICAL SAMPLING (MONTE CARLO)
# =============================================================================
def generate_virtual_cohort(
    n_patients: int = 35,
    random_seed: int = 42,
) -> List[PDToxicityParams]:
    """
    Generates a virtual patient cohort representing the TEMPO LUNG clinical trial
    treated population (N=35) with inter-individual variability (IIV).

    Statistical Distribution Sampling Mapped to Each Hematological Parameter:
    -------------------------------------------------------------------------
    1. Baseline Circulating Neutrophils (Circ0):
       - Distribution: Log-normal, parameterized as Circ0 = theta_Circ0 * exp(eta_Circ0),
         where eta_Circ0 ~ N(0, omega_Circ0^2).
       - Mean: 5.05 x 10^9 cells/L, CV: 28% (sigma = 0.28).
       - Rationale: Pretreated cancer patients exhibit significant inter-individual
         variability in baseline granulocyte reserves. Log-normal sampling guarantees
         strictly positive counts and reflects clinical population skewness.
       - Bounds: Clipped to [2.0, 9.0] x 10^9 cells/L.

    2. Mean Transit Time (MTT):
       - Distribution: Log-normal, MTT = theta_MTT * exp(eta_MTT), eta_MTT ~ N(0, omega_MTT^2).
       - Mean: 120.0 hours (~5.0 days delay), CV: 20% (sigma = 0.20).
       - Rationale: Represents biological transit and maturation duration through
         unbranched precursor stages in bone marrow.
       - Bounds: Clipped to [80.0, 160.0] hours.

    3. Cytokine Feedback Exponent (gamma):
       - Distribution: Log-normal, gamma = theta_gamma * exp(eta_gamma), eta_gamma ~ N(0, omega_gamma^2).
       - Mean: 0.22, CV: 20% (sigma = 0.20).
       - Rationale: Governs individual responsiveness of bone marrow progenitors to
         endogenous G-CSF surge during chemotherapy-induced neutropenia.
       - Bounds: Clipped to [0.12, 0.45].

    4. Drug Sensitivity / Half-Max Inhibitory Concentration (IC50):
       - Distribution: Log-normal, IC50 = theta_IC50 * exp(eta_IC50), eta_IC50 ~ N(0, omega_IC50^2).
       - Mean: 8.0 ng/mL, CV: 30% (sigma = 0.30).
       - Rationale: Reflects pharmacodynamic inter-individual heterogeneity in stem cell
         susceptibility and vinorelbine-induced mitotic arrest.
       - Bounds: Clipped to [3.0, 25.0] ng/mL.

    5. Absolute Oral Bioavailability (F):
       - Distribution: Gaussian (Normal), F ~ N(mu=0.36, sigma=0.035).
       - Bounds: Clipped to [0.30, 0.42].

    6. Systemic Clearance (Cl):
       - Distribution: Log-normal, Cl = theta_Cl * exp(eta_Cl), eta_Cl ~ N(0, omega_Cl^2).
       - Mean: 95.0 L/h, CV: 45% (sigma = 0.45).
       - Bounds: Clipped to [45.0, 280.0] L/h.

    7. Central Volume of Distribution (Vc):
       - Distribution: Gaussian (Normal), Vc ~ N(mu=22.2 L, sigma=2.5 L).
       - Bounds: Clipped to [16.0, 30.0] L.

    Parameters:
      n_patients (int): Number of virtual patients in cohort (default 35).
      random_seed (int): Pseudo-random number generator seed for reproducibility.

    Returns:
      List[PDToxicityParams]: List of 35 individualized parameter objects.
    """
    rng = np.random.default_rng(random_seed)

    # -------------------------------------------------------------------------
    # BLOCK 1: Baseline Neutrophil Count (Circ0) Sampling
    # -------------------------------------------------------------------------
    cv_circ0 = 0.28
    sigma_circ0 = np.sqrt(np.log(1.0 + cv_circ0**2))
    mu_circ0 = np.log(5.05) - 0.5 * sigma_circ0**2
    circ0_samples = np.clip(rng.lognormal(mu_circ0, sigma_circ0, n_patients), 2.0, 9.0)

    # -------------------------------------------------------------------------
    # BLOCK 2: Mean Transit Time (MTT) Sampling
    # -------------------------------------------------------------------------
    cv_mtt = 0.20
    sigma_mtt = np.sqrt(np.log(1.0 + cv_mtt**2))
    mu_mtt = np.log(120.0) - 0.5 * sigma_mtt**2
    mtt_samples = np.clip(rng.lognormal(mu_mtt, sigma_mtt, n_patients), 80.0, 160.0)

    # -------------------------------------------------------------------------
    # BLOCK 3: Endogenous Cytokine Feedback Exponent (gamma) Sampling
    # -------------------------------------------------------------------------
    cv_gamma = 0.20
    sigma_gamma = np.sqrt(np.log(1.0 + cv_gamma**2))
    mu_gamma = np.log(0.22) - 0.5 * sigma_gamma**2
    gamma_samples = np.clip(rng.lognormal(mu_gamma, sigma_gamma, n_patients), 0.12, 0.45)

    # -------------------------------------------------------------------------
    # BLOCK 4: Drug Sensitivity / IC50 Sampling
    # -------------------------------------------------------------------------
    cv_ic50 = 0.30
    sigma_ic50 = np.sqrt(np.log(1.0 + cv_ic50**2))
    mu_ic50 = np.log(8.0) - 0.5 * sigma_ic50**2
    ic50_samples = np.clip(rng.lognormal(mu_ic50, sigma_ic50, n_patients), 3.0, 25.0)

    # -------------------------------------------------------------------------
    # BLOCK 5: Pharmacokinetic Parameter Sampling (F, Cl, Vc)
    # -------------------------------------------------------------------------
    f_samples = np.clip(rng.normal(0.36, 0.035, n_patients), 0.30, 0.42)

    cv_cl = 0.45
    sigma_cl = np.sqrt(np.log(1.0 + cv_cl**2))
    mu_cl = np.log(95.0) - 0.5 * sigma_cl**2
    cl_samples = np.clip(rng.lognormal(mu_cl, sigma_cl, n_patients), 45.0, 280.0)

    vc_samples = np.clip(rng.normal(22.2, 2.5, n_patients), 16.0, 30.0)

    # Assemble cohort
    cohort = []
    for i in range(n_patients):
        p = PDToxicityParams(
            MTT=float(mtt_samples[i]),
            Circ0=float(circ0_samples[i]),
            gamma=float(gamma_samples[i]),
            IC50=float(ic50_samples[i]),
            Emax=1.0,
            F=float(f_samples[i]),
            Cl=float(cl_samples[i]),
            Vc=float(vc_samples[i]),
        )
        cohort.append(p)

    return cohort


# =============================================================================
# 4. FORWARD MONTE CARLO SIMULATION ENGINE (60-30-60 MG WEEKLY SCHEDULE)
# =============================================================================
def simulate_cohort(
    cohort: List[PDToxicityParams],
    t_end: float = 672.0,
    dt: float = 0.1,
) -> Dict[str, Any]:
    """
    Executes vectorized forward simulation across all virtual cohort patients
    over 4 weekly cycles of the metronomic 60-30-60 mg regimen using 4th-order
    Runge-Kutta (RK4) integration.

    Dosing Horizon:
      4-week duration (672 hours / 28 days) with weekly oral administration:
        - Day 1: 60 mg (t = 0h, 168h, 336h, 504h)
        - Day 2: 30 mg (t = 24h, 192h, 360h, 528h)
        - Day 4: 60 mg (t = 72h, 240h, 408h, 576h)

    Inline ODE Integration & State Evolution:
      At each discrete time step t:
        1. Check scheduled dose triggers and update gastrointestinal depot (q_depot).
        2. Evaluate pre-dose toxicity safety criteria (ANC < 1.5 x 10^9/L checkpoint).
        3. Evaluate 4th-order Runge-Kutta derivative stages across PK and Friberg compartments.
        4. Integrate transition from stem cells (PROL) -> transit chain (TR1-TR3) -> blood (CIRC).

    Parameters:
      cohort (List[PDToxicityParams]): List of 35 patient parameter sets.
      t_end (float): Simulation horizon in hours (672.0 h = 28 days).
      dt (float): Numerical integration time step (default 0.1 h).

    Returns:
      Dict[str, Any]: Complete cohort simulation dictionary.
    """
    n_patients = len(cohort)
    t_eval = np.arange(0.0, t_end + dt / 2.0, dt)
    n_steps = len(t_eval)

    # Extract vectorized parameter arrays across cohort
    Circ0_vec = np.array([p.Circ0 for p in cohort], dtype=float)
    MTT_vec = np.array([p.MTT for p in cohort], dtype=float)
    gamma_vec = np.array([p.gamma for p in cohort], dtype=float)
    IC50_vec = np.array([p.IC50 for p in cohort], dtype=float)
    F_vec = np.array([p.F for p in cohort], dtype=float)
    Cl_vec = np.array([p.Cl for p in cohort], dtype=float)
    Vc_vec = np.array([p.Vc for p in cohort], dtype=float)

    # Derived rate constants
    ka = 0.481
    k12 = 1.39
    k21 = 0.0337
    k13 = 2.46
    k31 = 0.402
    k10_vec = Cl_vec / Vc_vec
    ktr_vec = 4.0 / MTT_vec

    # 4-week Metronomic Dosing Schedule: (time_hours, dose_mg)
    dosing_schedule = []
    for week in range(4):
        t_week = week * 168.0
        dosing_schedule.append((t_week + 0.0, 60.0))    # Day 1: 60 mg
        dosing_schedule.append((t_week + 24.0, 30.0))   # Day 2: 30 mg
        dosing_schedule.append((t_week + 72.0, 60.0))   # Day 4: 60 mg

    # Vectorized state matrix: shape (9, n_patients)
    # Rows 0-3: PK compartments [q_depot, q_c, q_p2, q_p3] initialized at 0.0
    # Rows 4-8: PD compartments [PROL, TR1, TR2, TR3, CIRC] initialized at Circ0
    y = np.zeros((9, n_patients), dtype=float)
    y[4:, :] = Circ0_vec

    # Trajectory storage matrices
    circ_matrix = np.zeros((n_patients, n_steps), dtype=float)
    cp_matrix = np.zeros((n_patients, n_steps), dtype=float)
    min_circ = Circ0_vec.copy()
    nadir_times = np.zeros(n_patients, dtype=float)
    interrupted_flags = np.zeros(n_patients, dtype=bool)
    auc_24h_vec = np.zeros(n_patients, dtype=float)

    dose_idx = 0

    # Vectorized derivative evaluation function
    def compute_derivatives(y_curr: np.ndarray) -> np.ndarray:
        qd = y_curr[0, :]
        qc = y_curr[1, :]
        qp2 = y_curr[2, :]
        qp3 = y_curr[3, :]
        prol = y_curr[4, :]
        tr1 = y_curr[5, :]
        tr2 = y_curr[6, :]
        tr3 = y_curr[7, :]
        circ = y_curr[8, :]

        # Central plasma concentration (ng/mL)
        cp = np.maximum(0.0, (qc / Vc_vec) * 1000.0)

        # Pharmacodynamic Emax inhibition on proliferating progenitors
        eff = 1.0 - (cp / (cp + IC50_vec))

        # Endogenous cytokine G-CSF feedback amplification
        circ_safe = np.maximum(circ, 1e-12)
        fb = (Circ0_vec / circ_safe) ** gamma_vec

        # PK Derivatives
        abs_flux = ka * qd
        dqd = -abs_flux
        dqc = abs_flux - (k10_vec + k12 + k13) * qc + k21 * qp2 + k31 * qp3
        dqp2 = k12 * qc - k21 * qp2
        dqp3 = k13 * qc - k31 * qp3

        # PD Derivatives: Transit chain cascade
        dprol = ktr_vec * prol * eff * fb - ktr_vec * prol
        dtr1 = ktr_vec * (prol - tr1)
        dtr2 = ktr_vec * (tr1 - tr2)
        dtr3 = ktr_vec * (tr2 - tr3)
        dcirc = ktr_vec * (tr3 - circ)

        return np.array([dqd, dqc, dqp2, dqp3, dprol, dtr1, dtr2, dtr3, dcirc])

    # Time-stepping integration loop
    for step_i, t in enumerate(t_eval):
        # Handle dosing events and protocol checkpoints
        while dose_idx < len(dosing_schedule) and t >= dosing_schedule[dose_idx][0] - 1e-6:
            t_dose, d_mg = dosing_schedule[dose_idx]

            # Clinical Protocol Checkpoint:
            # If circulating neutrophils drop below 1.5 x 10^9/L at dose time,
            # treatment is interrupted/held per TEMPO LUNG trial safety rules.
            if t > 0.0:
                interrupted_flags |= (y[8, :] < 1.5)

            # Influx into absorption depot
            y[0, :] += F_vec * d_mg
            dose_idx += 1

        # Current circulating neutrophils and drug concentrations
        current_circ = y[8, :]
        current_cp = np.maximum(0.0, (y[1, :] / Vc_vec) * 1000.0)

        circ_matrix[:, step_i] = current_circ
        cp_matrix[:, step_i] = current_cp

        # Update nadir tracking
        new_nadir_mask = current_circ < min_circ
        min_circ[new_nadir_mask] = current_circ[new_nadir_mask]
        nadir_times[new_nadir_mask] = float(t)

        # Accumulate Day 1 AUC0-24h
        if t <= 24.0:
            auc_24h_vec += current_cp * dt

        # RK4 Integration Steps
        k1 = compute_derivatives(y)
        k2 = compute_derivatives(y + 0.5 * dt * k1)
        k3 = compute_derivatives(y + 0.5 * dt * k2)
        k4 = compute_derivatives(y + dt * k3)
        y = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    # Treatment interruption trigger: Grade 3/4 neutropenia, dosing delay, or overexposure AUC > 250
    grade3_4_mask = min_circ < 1.0
    overexposure_mask = auc_24h_vec > 250.0
    interrupted_flags |= grade3_4_mask | overexposure_mask

    return {
        "t": t_eval,
        "circ_matrix": circ_matrix,
        "cp_matrix": cp_matrix,
        "nadirs": min_circ,
        "nadir_times": nadir_times,
        "auc_24s": auc_24h_vec,
        "interrupted_flags": interrupted_flags,
        "cohort": cohort,
        "n_patients": n_patients,
    }


# =============================================================================
# 5. ENDPOINT EXTRACTION & ARRAY SLICING LOGIC
# =============================================================================
def extract_toxicity_endpoints(
    cohort_results: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Extracts the clinical hematological toxicity endpoints and treatment interruption
    percentages from the simulated virtual cohort trajectories.

    Array Slicing & Threshold Logic:
    --------------------------------
    1. Grade III/IV Severe / Life-Threatening Neutropenia:
       - CTCAE Definition: Absolute Neutrophil Count (ANC) nadir dropping below
         1.0 x 10^9 cells/L (Grade 3: 0.5 - 1.0, Grade 4: < 0.5 x 10^9/L).
       - Extraction Logic:
           nadirs = cohort_results['nadirs']  # 1D array of min(circ) for each patient
           grade3_4_mask = nadirs < 1.0       # Boolean indexing array
           grade3_4_count = np.sum(grade3_4_mask)
           grade3_4_pct = (grade3_4_count / n_patients) * 100.0

    2. CTCAE Severity Stratification:
       - Grade 0 / Normal: Nadir >= 2.0 x 10^9 cells/L
       - Grade 1 / Mild:   1.5 <= Nadir < 2.0 x 10^9 cells/L
       - Grade 2 / Moderate: 1.0 <= Nadir < 1.5 x 10^9 cells/L
       - Grade 3 / Severe: 0.5 <= Nadir < 1.0 x 10^9 cells/L
       - Grade 4 / Critical: Nadir < 0.5 x 10^9 cells/L

    3. Treatment Interruption due to Adverse Events (AEs):
       - Clinical Protocol Definition (TEMPO LUNG Trial):
         Patients requiring dose delay, cycle hold, or treatment interruption
         due to myelosuppressive toxicity (Grade 3/4 nadir < 1.0), pre-dose
         neutropenic hold (ANC < 1.5 x 10^9/L at scheduled dosing checkpoint),
         or toxic overexposure (Day 1 AUC0-24h > 250 ng*h/mL).
       - Extraction Logic:
           interrupted_flags = cohort_results['interrupted_flags'] # Boolean mask
           interruption_count = np.sum(interrupted_flags)
           interruption_pct = (interruption_count / n_patients) * 100.0

    Parameters:
      cohort_results (Dict[str, Any]): Dictionary output from simulate_cohort.

    Returns:
      Dict[str, Any]: Formatted dictionary containing counts, percentages, and masks.
    """
    n_patients = cohort_results["n_patients"]
    nadirs = cohort_results["nadirs"]
    interrupted_flags = cohort_results["interrupted_flags"]

    # -------------------------------------------------------------------------
    # Array Slicing: Grade III/IV Neutropenia
    # -------------------------------------------------------------------------
    grade3_mask = (nadirs >= 0.5) & (nadirs < 1.0)
    grade4_mask = nadirs < 0.5
    grade3_4_mask = nadirs < 1.0

    grade3_count = int(np.sum(grade3_mask))
    grade4_count = int(np.sum(grade4_mask))
    grade3_4_count = int(np.sum(grade3_4_mask))

    grade3_pct = (grade3_count / n_patients) * 100.0
    grade4_pct = (grade4_count / n_patients) * 100.0
    grade3_4_pct = (grade3_4_count / n_patients) * 100.0

    # -------------------------------------------------------------------------
    # Array Slicing: Treatment Interruption
    # -------------------------------------------------------------------------
    interruption_count = int(np.sum(interrupted_flags))
    interruption_pct = (interruption_count / n_patients) * 100.0

    # Summary Statistics for Nadirs
    nadir_mean = float(np.mean(nadirs))
    nadir_median = float(np.median(nadirs))
    nadir_sd = float(np.std(nadirs, ddof=1))
    nadir_min = float(np.min(nadirs))
    nadir_max = float(np.max(nadirs))

    return {
        "n_patients": n_patients,
        "grade3_count": grade3_count,
        "grade4_count": grade4_count,
        "grade3_4_count": grade3_4_count,
        "grade3_pct": grade3_pct,
        "grade4_pct": grade4_pct,
        "grade3_4_pct": grade3_4_pct,
        "grade3_4_mask": grade3_4_mask,
        "interruption_count": interruption_count,
        "interruption_pct": interruption_pct,
        "interrupted_mask": interrupted_flags,
        "nadir_mean": nadir_mean,
        "nadir_median": nadir_median,
        "nadir_sd": nadir_sd,
        "nadir_min": nadir_min,
        "nadir_max": nadir_max,
    }


# =============================================================================
# 6. VISUALIZATION & TRAJECTORY PLOTTING
# =============================================================================
def plot_cohort_trajectories(
    cohort_results: Dict[str, Any],
    endpoints: Dict[str, Any],
    save_path: str = "pd_toxicity_submodel_actual_trajectories.png",
) -> None:
    """
    Generates a publication-grade multi-panel figure displaying individual virtual
    patient trajectories, median/percentile bands, nadir distributions, and PK profiles.
    """
    t = cohort_results["t"]
    t_days = t / 24.0
    circ_matrix = cohort_results["circ_matrix"]
    cp_matrix = cohort_results["cp_matrix"]
    nadirs = cohort_results["nadirs"]
    n_patients = cohort_results["n_patients"]

    # Compute trajectory percentiles across cohort
    p5 = np.percentile(circ_matrix, 5, axis=0)
    p25 = np.percentile(circ_matrix, 25, axis=0)
    p50 = np.percentile(circ_matrix, 50, axis=0)
    p75 = np.percentile(circ_matrix, 75, axis=0)
    p95 = np.percentile(circ_matrix, 95, axis=0)

    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14, 11), dpi=300)

    # -------------------------------------------------------------------------
    # Panel 1: Circulating Neutrophil Dynamics (Individual Spaghettis + Percentiles)
    # -------------------------------------------------------------------------
    for i in range(n_patients):
        ax1.plot(t_days, circ_matrix[i, :], color="#BDC3C7", lw=0.8, alpha=0.5)

    ax1.fill_between(t_days, p5, p95, color="#E74C3C", alpha=0.15, label="5th - 95th Percentile")
    ax1.fill_between(t_days, p25, p75, color="#E74C3C", alpha=0.25, label="25th - 75th Percentile")
    ax1.plot(t_days, p50, color="#C0392B", lw=2.5, label=r"Cohort Median ($\mathrm{CIRC}$)")

    # CTCAE Toxicity Thresholds
    ax1.axhline(2.0, color="#F39C12", linestyle=":", lw=1.2, label="Grade 1 Mild (2.0 x 10^9/L)")
    ax1.axhline(1.0, color="#D35400", linestyle="--", lw=1.5, label="Grade 3 Severe (1.0 x 10^9/L)")
    ax1.axhline(0.5, color="#7B241C", linestyle=":", lw=1.2, label="Grade 4 Life-Threatening (0.5 x 10^9/L)")

    ax1.set_title(f"A. Virtual Cohort Circulating Neutrophil Trajectories (N={n_patients})", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Time (Days)", fontsize=10)
    ax1.set_ylabel("Neutrophils ($10^9$ cells/L)", fontsize=10)
    ax1.set_ylim(0.0, 10.0)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="upper right", framealpha=0.9, fontsize=8)

    # -------------------------------------------------------------------------
    # Panel 2: Pharmacokinetic Exposure Across Metronomic 60-30-60 mg Cycles
    # -------------------------------------------------------------------------
    cp_p50 = np.percentile(cp_matrix, 50, axis=0)
    cp_p5 = np.percentile(cp_matrix, 5, axis=0)
    cp_p95 = np.percentile(cp_matrix, 95, axis=0)

    for i in range(n_patients):
        ax2.plot(t_days, cp_matrix[i, :], color="#A2D9CE", lw=0.6, alpha=0.4)

    ax2.fill_between(t_days, cp_p5, cp_p95, color="#16A085", alpha=0.2, label="5th - 95th Percentile")
    ax2.plot(t_days, cp_p50, color="#0E6251", lw=2.0, label="Median Central Plasma $C_p$")

    ax2.set_title("B. Vinorelbine Plasma Concentration Profile (60-30-60 mg Schedule)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Time (Days)", fontsize=10)
    ax2.set_ylabel("Plasma $C_p$ (ng/mL)", fontsize=10)
    ax2.set_yscale("log")
    ax2.grid(True, which="both", linestyle=":", alpha=0.6)
    ax2.legend(loc="upper right", framealpha=0.9, fontsize=8.5)

    # -------------------------------------------------------------------------
    # Panel 3: Patient Nadir Distribution & CTCAE Toxicity Categories
    # -------------------------------------------------------------------------
    bins = np.linspace(0.0, 6.0, 25)
    ax3.hist(nadirs, bins=bins, color="#3498DB", edgecolor="#2980B9", alpha=0.8, rwidth=0.85)
    ax3.axvline(1.0, color="#C0392B", linestyle="--", lw=2.0, label=f"Grade III/IV Threshold (1.0)\nObserved: {endpoints['grade3_4_pct']:.1f}% ({endpoints['grade3_4_count']}/{n_patients})")
    ax3.axvline(np.median(nadirs), color="#27AE60", linestyle="-", lw=1.8, label=f"Median Nadir: {np.median(nadirs):.2f} x10^9/L")

    ax3.set_title("C. Absolute Neutrophil Count (ANC) Nadir Distribution", fontsize=11, fontweight="bold")
    ax3.set_xlabel("Nadir Neutrophil Count ($10^9$ cells/L)", fontsize=10)
    ax3.set_ylabel("Number of Virtual Patients", fontsize=10)
    ax3.grid(True, linestyle=":", alpha=0.6)
    ax3.legend(loc="upper right", framealpha=0.9, fontsize=8.5)

    # -------------------------------------------------------------------------
    # Panel 4: Clinical Toxicity Endpoint Summary & Proportions
    # -------------------------------------------------------------------------
    categories = ["Grade III/IV\nNeutropenia", "Treatment\nInterruption", "Grade 1-2\nMild/Mod", "Grade 0\nNo Toxicity"]
    g12_count = int(np.sum((nadirs >= 1.0) & (nadirs < 2.0)))
    g0_count = int(np.sum(nadirs >= 2.0))
    counts = [
        endpoints["grade3_4_count"],
        endpoints["interruption_count"],
        g12_count,
        g0_count,
    ]
    percentages = [
        endpoints["grade3_4_pct"],
        endpoints["interruption_pct"],
        (g12_count / n_patients) * 100.0,
        (g0_count / n_patients) * 100.0,
    ]
    colors = ["#C0392B", "#E67E22", "#F1C40F", "#27AE60"]

    bars = ax4.bar(categories, percentages, color=colors, edgecolor="#2C3E50", alpha=0.85, width=0.55)
    for bar_i, (count_i, pct_i) in zip(bars, zip(counts, percentages)):
        height = bar_i.get_height()
        ax4.text(
            bar_i.get_x() + bar_i.get_width() / 2.0,
            height + 1.5,
            f"{pct_i:.1f}%\n({count_i}/{n_patients})",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    ax4.set_title("D. Cohort Toxicity Rates vs. Interruption Incidence", fontsize=11, fontweight="bold")
    ax4.set_ylabel("Incidence in Virtual Cohort (%)", fontsize=10)
    ax4.set_ylim(0, 100)
    ax4.grid(True, linestyle=":", alpha=0.6, axis="y")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"Cohort trajectory figure successfully saved to: {save_path}")
    plt.close(fig)


# =============================================================================
# 7. MAIN SCRIPT EXECUTION BLOCK
# =============================================================================
if __name__ == "__main__":
    print("=" * 80)
    print("   PD TOXICITY SUB-MODEL: VIRTUAL COHORT FORWARD SIMULATION")
    print("   TEMPO LUNG Trial Metronomic Oral Vinorelbine (60-30-60 mg/week)")
    print("=" * 80)

    # 1. Generate virtual cohort of 35 patients representing TEMPO LUNG treated population
    print("\n[Step 1] Sampling virtual cohort of N=35 patients with inter-individual variability...")
    cohort = generate_virtual_cohort(n_patients=35, random_seed=42)
    print(f"  - Total Virtual Patients: {len(cohort)}")
    print(f"  - Baseline Circ0 Range: {min(p.Circ0 for p in cohort):.2f} to {max(p.Circ0 for p in cohort):.2f} x 10^9 cells/L (Mean: {np.mean([p.Circ0 for p in cohort]):.2f})")
    print(f"  - Mean Transit Time (MTT) Range: {min(p.MTT for p in cohort):.1f} to {max(p.MTT for p in cohort):.1f} h (Mean: {np.mean([p.MTT for p in cohort]):.1f})")
    print(f"  - Cytokine Feedback (gamma) Range: {min(p.gamma for p in cohort):.3f} to {max(p.gamma for p in cohort):.3f} (Mean: {np.mean([p.gamma for p in cohort]):.3f})")
    print(f"  - Drug Sensitivity (IC50) Range: {min(p.IC50 for p in cohort):.2f} to {max(p.IC50 for p in cohort):.2f} ng/mL (Mean: {np.mean([p.IC50 for p in cohort]):.2f})")

    # 2. Forward simulation over 4 weekly cycles (672 hours)
    print("\n[Step 2] Executing forward Monte Carlo ODE simulations (4-week metronomic horizon)...")
    sim_data = simulate_cohort(cohort, t_end=672.0, dt=0.1)
    print("  - ODE Integration completed successfully across all 35 patients!")
    print(f"  - Evaluated Time Horizon: 0.0 to {sim_data['t'][-1]:.1f} hours ({sim_data['t'][-1]/24.0:.1f} days)")

    # 3. Extract clinical hematological endpoints and treatment interruptions
    print("\n[Step 3] Extracting clinical hematological toxicity endpoints...")
    endpoints = extract_toxicity_endpoints(sim_data)

    print("\n" + "-" * 60)
    print("                 SIMULATION ENDPOINT SUMMARY")
    print("-" * 60)
    print(f"  Virtual Cohort Sample Size (N) : {endpoints['n_patients']}")
    print(f"  Grade III/IV Neutropenia       : {endpoints['grade3_4_count']}/{endpoints['n_patients']} ({endpoints['grade3_4_pct']:.1f}%)")
    print(f"    - Grade 3 (Severe)           : {endpoints['grade3_count']}/{endpoints['n_patients']} ({endpoints['grade3_pct']:.1f}%)")
    print(f"    - Grade 4 (Life-Threatening) : {endpoints['grade4_count']}/{endpoints['n_patients']} ({endpoints['grade4_pct']:.1f}%)")
    print(f"  Treatment Interruption due to AEs: {endpoints['interruption_count']}/{endpoints['n_patients']} ({endpoints['interruption_pct']:.1f}%)")
    print(f"  Neutrophil Nadir Distribution : Mean={endpoints['nadir_mean']:.2f}, Median={endpoints['nadir_median']:.2f}, SD={endpoints['nadir_sd']:.2f}")
    print(f"                                  Range=[{endpoints['nadir_min']:.2f}, {endpoints['nadir_max']:.2f}] x 10^9 cells/L")
    print("-" * 60)

    # 4. Generate trajectory and distribution visualization
    print("\n[Step 4] Generating publication-quality cohort trajectory plot...")
    plot_cohort_trajectories(sim_data, endpoints, save_path="pd_toxicity_submodel_actual_trajectories.png")

    print("\nSimulation and extraction pipeline executed successfully!")
    print("=" * 80)
