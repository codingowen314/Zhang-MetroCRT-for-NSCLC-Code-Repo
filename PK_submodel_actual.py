"""
PK_submodel_actual.py
======================
Pharmacokinetic (PK) Sub-Model for Oral Vinorelbine.

Biological and Mathematical Overview:
-------------------------------------
A linear three-compartment open pharmacokinetic model describing the disposition
kinetics of oral vinorelbine in cancer patients following Variol et al. (2002).
The architecture comprises:
  - Compartment 0 (Depot/Gut):   q_depot (Absorption site drug mass, mg)
  - Compartment 1 (Central):     q_c     (Central vascular/organ mass, mg)
  - Compartment 2 (Shallow):     q_p2    (Rapidly equilibrating tissue mass, mg)
  - Compartment 3 (Deep):        q_p3    (Slowly equilibrating, high-affinity tissue mass, mg)

Governing Differential Equations:
---------------------------------
  dq_depot/dt = -ka * q_depot                           (for t >= t_lag)
  dq_c/dt     = ka * q_depot - (k10 + k12 + k13)*q_c + k21*q_p2 + k31*q_p3
  dq_p2/dt    = k12*q_c - k21*q_p2
  dq_p3/dt    = k13*q_c - k31*q_p3

Where:
  - k10 = Cl / Vc (continuous elimination rate constant from central compartment)
  - k12, k21: distribution rate constants between central and shallow peripheral compartments
  - k13, k31: distribution rate constants between central and deep peripheral compartments
  - ka: first-order oral absorption rate constant
  - t_lag: obligatory absorption lag time

References:
  - Variol P, et al. Population pharmacokinetics of oral and intravenous vinorelbine
    in cancer patients. Eur J Clin Pharmacol. 2002;58(5):333-344.
"""

from dataclasses import dataclass, asdict
from typing import Tuple, Optional, Dict, Any, List
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Safe fallback for numerical integration across numpy versions
trapezoid = getattr(np, "trapezoid", getattr(np, "trapz", None))


# =============================================================================
# 1. PARAMETERS & CONFIGURATION
# =============================================================================
@dataclass(frozen=True)
class VinorelbinePKParams:
    """
    Structured dataclass holding physiological, pharmacokinetic, and administration
    parameters for the 3-compartment oral vinorelbine disposition model.
    """
    # Absolute Oral Bioavailability and Absorption Kinetics
    F: float = 0.360            # Absolute oral bioavailability fraction (36.0% +/- 3.1%)
    ka: float = 0.481           # First-order absorption rate constant (0.481 +/- 0.091 1/h)
    t_lag: float = 0.15         # Gastrointestinal absorption lag time (0.15 +/- 0.01 h)

    # Clearance and Central Distribution Volume
    Cl: float = 41.9            # Systemic clearance (41.9 +/- 2.8 L/h, or covariate-adjusted)
    Vc: float = 22.2            # Central volume of distribution (22.2 +/- 1.5 L)

    # Inter-compartmental Transfer Rate Constants (1/h) from Variol et al.
    k12: float = 1.39           # Central -> Shallow Peripheral (1.39 +/- 0.16 1/h)
    k21: float = 0.0337         # Shallow Peripheral -> Central (0.0337 +/- 0.00247 1/h)
    k13: float = 2.46           # Central -> Deep Peripheral (2.46 +/- 0.48 1/h)
    k31: float = 0.402          # Deep Peripheral -> Central (0.402 +/- 0.0351 1/h)

    # Standard Clinical Oral Dose (mg)
    dose_mg: float = 60.0       # Administered nominal oral dose (mg)

    @property
    def k10(self) -> float:
        """
        Continuous first-order elimination rate constant from the central compartment:
        k10 = Cl / Vc (units: 1/h).
        """
        return self.Cl / self.Vc

    @property
    def V2(self) -> float:
        """Apparent distribution volume of shallow peripheral compartment (L): V2 = (k12/k21)*Vc."""
        return (self.k12 / self.k21) * self.Vc

    @property
    def V3(self) -> float:
        """Apparent distribution volume of deep peripheral compartment (L): V3 = (k13/k31)*Vc."""
        return (self.k13 / self.k31) * self.Vc

    @classmethod
    def from_covariates(
        cls,
        bsa: float = 1.79,          # Body surface area (m^2)
        crcl_low: bool = False,     # Creatinine clearance < 70 mL/min indicator
        transa_high: bool = False,  # Transaminases AST/ALT elevated indicator
        plt: float = 400.0,         # Platelet count (x 10^9 / L)
        alp: float = 0.0,           # Alkaline phosphatase elevated indicator
        fed: bool = False,          # Fed state indicator (increases absorption lag time)
        dose_mg: float = 60.0,      # Administered dose in mg
    ) -> "VinorelbinePKParams":
        """
        Computes individualized pharmacokinetic parameters from baseline patient covariates
        according to the Variol population covariate relationships:
          - Clearance: scaled by BSA, renal impairment, hepatic transaminases, and platelets.
          - Bioavailability: adjusted by baseline ALP levels.
          - Absorption lag time: adjusted for fasting vs. fed GI transit states.
        """
        # Systemic clearance covariate model
        crcl_penalty = 1.0 - 0.18 * (1.0 if crcl_low else 0.0)
        transa_penalty = 1.0 - 0.10 * (1.0 if transa_high else 0.0)
        plt_factor = np.exp(-0.00160 * (plt - 400.0))
        cl_individual = 30.2 * bsa * crcl_penalty * transa_penalty * plt_factor

        # Bioavailability covariate model: F = 0.37 * (1 + 0.23 * ALP)
        f_individual = 0.37 * (1.0 + 0.23 * (1.0 if alp else 0.0))

        # Absorption lag time covariate model: t_lag = 0.15 * (1 + 0.90 * Fed)
        tlag_individual = 0.15 * (1.0 + 0.90 * (1.0 if fed else 0.0))

        # Central volume allometric scaling by BSA
        vc_individual = 22.2 * (bsa / 1.79)

        return cls(
            F=f_individual,
            Cl=cl_individual,
            Vc=vc_individual,
            ka=0.481,
            t_lag=tlag_individual,
            k12=1.39,
            k21=0.0337,
            k13=2.46,
            k31=0.402,
            dose_mg=dose_mg,
        )

    def to_dict(self) -> Dict[str, Any]:
        """Exports the parameter set as a standard dictionary."""
        return asdict(self)


# =============================================================================
# 2. ODE SYSTEM FUNCTION
# =============================================================================
def system(t: float, y: np.ndarray, params: VinorelbinePKParams) -> np.ndarray:
    """
    Vector-based ODE system for the 3-compartment oral vinorelbine disposition model.

    Mathematical Representation:
      dy[0]/dt (Depot)   = -ka * q_depot                  (for t >= t_lag)
      dy[1]/dt (Central) = ka*q_depot - (k10+k12+k13)*q_c + k21*q_p2 + k31*q_p3
      dy[2]/dt (Shallow) = k12*q_c - k21*q_p2
      dy[3]/dt (Deep)    = k13*q_c - k31*q_p3

    Parameters:
      t (float): Current simulation time (hours).
      y (np.ndarray): State vector [q_depot, q_c, q_p2, q_p3] containing drug mass (mg).
      params (VinorelbinePKParams): Dataclass holding disposition rate constants.

    Returns:
      np.ndarray: Derivatives vector [dq_depot/dt, dq_c/dt, dq_p2/dt, dq_p3/dt].
    """
    # Unpack compartmental drug masses (mg)
    q_depot, q_c, q_p2, q_p3 = y

    # First-order oral absorption is active only after the obligatory lag time (t >= t_lag)
    if t >= params.t_lag:
        dq_depot_dt = -params.ka * q_depot
        absorption_flux = params.ka * q_depot
    else:
        dq_depot_dt = 0.0
        absorption_flux = 0.0

    # Central compartment rate of change:
    # Influx: oral absorption + return from shallow peripheral (k21) + return from deep peripheral (k31)
    # Efflux: systemic clearance elimination (k10) + shallow transfer (k12) + deep transfer (k13)
    dq_c_dt = (
        absorption_flux
        - (params.k10 + params.k12 + params.k13) * q_c
        + params.k21 * q_p2
        + params.k31 * q_p3
    )

    # Shallow peripheral compartment: rapid distribution equilibrium
    dq_p2_dt = params.k12 * q_c - params.k21 * q_p2

    # Deep peripheral compartment: high-affinity, slow tissue uptake & redistribution
    dq_p3_dt = params.k13 * q_c - params.k31 * q_p3

    return np.array([dq_depot_dt, dq_c_dt, dq_p2_dt, dq_p3_dt], dtype=float)


# =============================================================================
# 3. NUMERICAL INTEGRATION RUNNER
# =============================================================================
def run_simulation(
    params: Optional[VinorelbinePKParams] = None,
    t_span: Tuple[float, float] = (0.0, 120.0),
    dt: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, VinorelbinePKParams]:
    """
    Integrates the 3-compartment ODE system for a single oral vinorelbine dose
    over a specified time horizon using 4th-order Runge-Kutta (RK4).

    Parameters:
      params: Instance of VinorelbinePKParams (defaults to typical population values).
      t_span: Integration interval (t_start, t_end) in hours (default 0 to 120 h).
      dt: Numerical integration time step (hours).

    Returns:
      t_eval: 1D array of time points (hours).
      y_sol: 2D array of state masses (mg) [4, n_steps].
      cp: 1D array of central plasma drug concentrations (ng/mL).
      params: The VinorelbinePKParams configuration used.
    """
    if params is None:
        params = VinorelbinePKParams()

    t_eval = np.arange(t_span[0], t_span[1] + dt / 2.0, dt)
    n_steps = len(t_eval)

    # Initial condition: bioavailable fraction of the dose enters the absorption depot at t=0
    # y0 = [q_depot(0), q_c(0), q_p2(0), q_p3(0)]
    y = np.array([params.F * params.dose_mg, 0.0, 0.0, 0.0], dtype=float)
    y_sol = np.zeros((4, n_steps), dtype=float)

    # Runge-Kutta 4th Order (RK4) time-stepping integration loop
    for step_i, t in enumerate(t_eval):
        y_sol[:, step_i] = y

        # Compute RK4 stage slopes
        k1 = system(t, y, params)
        k2 = system(t + 0.5 * dt, y + 0.5 * dt * k1, params)
        k3 = system(t + 0.5 * dt, y + 0.5 * dt * k2, params)
        k4 = system(t + dt, y + dt * k3, params)

        # Weighted state update
        y = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    # Compute central plasma concentration (mg/L -> ng/mL)
    cp = (y_sol[1, :] / params.Vc) * 1000.0
    return t_eval, y_sol, cp, params


# =============================================================================
# 4. TRAJECTORY PLOTTING & VISUALIZATION
# =============================================================================
def plot_trajectories(
    t_eval: np.ndarray,
    y_sol: np.ndarray,
    cp: np.ndarray,
    params: VinorelbinePKParams,
    save_path: str = "vinorelbine_pk_trajectory.png",
) -> None:
    """
    Generates a publication-ready 2-panel figure showing compartmental drug masses
    and the corresponding log-scale central plasma concentration profile.
    """
    q_depot = y_sol[0, :]
    q_c = y_sol[1, :]
    q_p2 = y_sol[2, :]
    q_p3 = y_sol[3, :]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 9), sharex=True, dpi=300)

    # Subplot 1: Compartmental Drug Mass Dynamics (Linear Scale)
    ax1.plot(t_eval, q_depot, label=r"Absorption Depot ($q_{\mathrm{depot}}$)", color="#E67E22", lw=2, linestyle="--")
    ax1.plot(t_eval, q_c, label=r"Central Compartment ($q_c$)", color="#2980B9", lw=2)
    ax1.plot(t_eval, q_p2, label=r"Shallow Peripheral ($q_{p2}$)", color="#27AE60", lw=2)
    ax1.plot(t_eval, q_p3, label=r"Deep Peripheral ($q_{p3}$)", color="#8E44AD", lw=2)

    ax1.set_title(f"Oral Vinorelbine ({params.dose_mg:.0f} mg) 3-Compartment Disposition Dynamics", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Drug Mass (mg)", fontsize=11)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="upper right", framealpha=0.9, fontsize=9.5)

    # Subplot 2: Central Plasma Concentration (Semi-Log Scale)
    ax2.plot(t_eval, cp, label=r"Central Plasma Concentration $C_p(t) = \frac{q_c(t)}{V_c}$", color="#C0392B", lw=2.2)
    ax2.set_yscale("log")
    ax2.set_title("Central Plasma Concentration Profile ($C_p$)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Time Post-Dose (hours)", fontsize=11)
    ax2.set_ylabel("Plasma Concentration (ng/mL) [Log Scale]", fontsize=11)
    ax2.grid(True, which="both", linestyle=":", alpha=0.6)
    ax2.legend(loc="upper right", framealpha=0.9, fontsize=9.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"PK trajectory figure successfully saved to: {save_path}")
    plt.close(fig)


# =============================================================================
# 5. SCRIPT EXECUTION
# =============================================================================
if __name__ == "__main__":
    print("=" * 80)
    print("   VINORELBINE 3-COMPARTMENT PK MODEL (PK_submodel_actual)")
    print("=" * 80)

    # Instantiate baseline parameters (60 mg oral dose)
    pk_params = VinorelbinePKParams(dose_mg=60.0)
    print("Simulating single 60 mg oral vinorelbine disposition profile...")

    t, y, cp_curve, p = run_simulation(params=pk_params, t_span=(0.0, 120.0), dt=0.05)

    # Compute key pharmacokinetic metrics for single dose
    idx_24 = int(round(24.0 / 0.05))
    cmax = float(np.max(cp_curve))
    tmax = float(t[np.argmax(cp_curve)])
    auc_0_24 = float(trapezoid(cp_curve[:idx_24 + 1], t[:idx_24 + 1]))
    c_24 = float(cp_curve[idx_24])

    print("Disposition Simulation Results:")
    print(f"  - Dose: {p.dose_mg:.1f} mg (Oral)")
    print(f"  - Bioavailability (F): {p.F * 100:.1f}%")
    print(f"  - Clearance (Cl): {p.Cl:.1f} L/h | Central Volume (Vc): {p.Vc:.1f} L")
    print(f"  - Absorption Rate (ka): {p.ka:.3f} 1/h | Lag Time: {p.t_lag:.2f} h")
    print(f"  - Peak Concentration (Cmax): {cmax:.2f} ng/mL at Tmax = {tmax:.2f} h")
    print(f"  - Exposure (AUC0-24h): {auc_0_24:.2f} ng.h/mL")
    print(f"  - 24-hour Trough Concentration (C24h): {c_24:.2f} ng/mL")
    print(f"  - Deep Peripheral Peak Mass: {np.max(y[3, :]):.2f} mg")

    plot_trajectories(t, y, cp_curve, p, save_path="vinorelbine_pk_trajectory.png")
    print("=" * 80)
