# -*- coding: utf-8 -*-
"""
================================================================================
Transverse-Field Ising Model as a Framework for Financial Markets
================================================================================

Supplementary Material

Authors:
    João Lucas de Pinho Carvalho
    Department of Mathematics — Federal Center for Technological Education of Minas Gerais (CEFET-MG)
    Belo Horizonte, MG, Brazil
    
    Leonardo dos Santos Lima
    Department of Physics — Federal Center for Technological Education of Minas Gerais (CEFET-MG)
    Belo Horizonte, MG, Brazil
    

Reference:
    CARVALHO, J.L.P., LIMA, L.S. (2026) - Transverse-Field Ising Model as a
    Framework for Financial Markets. Physica A.

================================================================================
"""

import warnings
from dataclasses import dataclass
from typing import Tuple, Dict, List

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch

from scipy.optimize import fsolve, curve_fit
from scipy.stats import norm, kurtosis, skew, t as student_t

try:
    import yfinance as yf
except ImportError:
    import subprocess
    subprocess.check_call(['pip', 'install', 'yfinance', '-q'])
    import yfinance as yf

warnings.filterwarnings('ignore')

# Global figure style
plt.rcParams.update({
    'figure.figsize': (12, 8),
    'font.size': 12,
    'axes.labelsize': 14,
    'axes.titlesize': 14,
    'legend.fontsize': 11,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'figure.dpi': 100,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'lines.linewidth': 1.5,
    'axes.spines.top': False,
    'axes.spines.right': False
})

np.random.seed(42)


# ============================================================================
# Mean-field TFIM model
# ============================================================================

@dataclass
class TFIMParameters:
    """Parameters of the mean-field TFIM with periodic external field."""
    J: float = 1.0
    z: int = 4
    Gamma: float = 1.0
    beta: float = 2.0
    h0: float = 0.0
    h1: float = 0.0
    omega: float = 0.1

    def __post_init__(self):
        if self.J < 0:
            raise ValueError("J must be non-negative (ferromagnetic coupling).")
        if self.z < 1:
            raise ValueError("Coordination number z must be >= 1.")
        if self.Gamma < 0:
            raise ValueError("Gamma must be non-negative.")
        if self.beta <= 0:
            raise ValueError("beta must be positive (finite temperature).")

    @property
    def zJ(self) -> float:
        return self.z * self.J

    @property
    def Gamma_c(self) -> float:
        """Quantum critical point at T=0: Γ_c = zJ."""
        return self.zJ

    # Backwards-compatible alias
    Gamma_c_T0 = Gamma_c

    def external_field(self, t: float) -> float:
        """Time-dependent external field h(t) = h0 + h1 cos(ω t)."""
        return self.h0 + self.h1 * np.cos(self.omega * t)


class TFIMMarketModel:
    """Mean-field TFIM iterated map for the magnetisation m(t)."""

    def __init__(self, params: TFIMParameters):
        self.params = params
        self.magnetization = None
        self.returns = None
        self.volatility = None
        self.time = None
        self._epsilon = 1e-12

    def Omega(self, m: float, h: float) -> float:
        """Effective field magnitude Ω = sqrt((h+zJm)^2 + Γ^2)."""
        h_eff = h + self.params.zJ * m
        return np.sqrt(h_eff**2 + self.params.Gamma**2 + self._epsilon)

    def map_function(self, m: float, h: float) -> float:
        """Self-consistency map f(m) = (h_eff/Ω) tanh(βΩ/2)."""
        h_eff = h + self.params.zJ * m
        omega = self.Omega(m, h)
        if self.params.Gamma < self._epsilon:
            return np.tanh(self.params.beta * h_eff)
        return (h_eff / omega) * np.tanh(0.5 * self.params.beta * omega)

    def map_derivative(self, m: float, h: float) -> float:
        """Analytical derivative df/dm used for the Lyapunov exponent."""
        h_eff = h + self.params.zJ * m
        omega = self.Omega(m, h)
        zJ = self.params.zJ
        beta = self.params.beta
        Gamma = self.params.Gamma

        if Gamma < self._epsilon:
            return beta * zJ * (1 - np.tanh(beta * h_eff)**2)

        omega_cb = omega**3
        tanh_term = np.tanh(0.5 * beta * omega)
        sech2_term = 1.0 - tanh_term**2

        term1 = (zJ * Gamma**2 / omega_cb) * tanh_term
        term2 = (h_eff / omega) * (0.5 * beta * zJ * h_eff / omega) * sech2_term
        return term1 + term2

    def iterate(self, n_steps: int, m0: float = 0.5,
                n_transient: int = 0) -> Tuple[np.ndarray, np.ndarray]:
        """Iterate the map for (n_steps + n_transient) steps and discard transient."""
        total_steps = n_steps + n_transient
        m = np.zeros(total_steps)
        m[0] = m0

        for n in range(total_steps - 1):
            h_n = self.params.external_field(n)
            m[n + 1] = self.map_function(m[n], h_n)

        self.time = np.arange(n_steps)
        self.magnetization = m[n_transient:]
        return self.time, self.magnetization

    def compute_returns(self, method: str = 'difference') -> np.ndarray:
        """Returns from the magnetisation series: r(t) = Δm(t) or m(t)/σ_m."""
        if self.magnetization is None:
            raise ValueError("Call iterate() first.")

        if method == 'difference':
            self.returns = np.diff(self.magnetization)
        elif method == 'level':
            mu = np.std(self.magnetization) + self._epsilon
            self.returns = self.magnetization[1:] / mu
        else:
            raise ValueError(f"Unknown method '{method}'.")

        self.volatility = np.abs(self.returns)
        return self.returns

    def compute_lyapunov_exponent(self, n_steps: int = 10000,
                                  m0: float = 0.5,
                                  n_transient: int = 1000) -> float:
        """Largest Lyapunov exponent λ via the time average of log|df/dm|."""
        total = n_steps + n_transient
        m = m0
        lyap_sum = 0.0
        count = 0

        for n in range(total):
            h_n = self.params.external_field(n)
            if n >= n_transient:
                df = self.map_derivative(m, h_n)
                if abs(df) > self._epsilon:
                    lyap_sum += np.log(abs(df))
                    count += 1
            m = self.map_function(m, h_n)

        return lyap_sum / count if count > 0 else 0.0

    def find_equilibrium_magnetization(self, h: float = 0.0,
                                       m_guess: float = 0.5) -> float:
        """Solve the self-consistency equation m* = f(m*) for static h."""
        def equation(m):
            return m - self.map_function(m, h)

        try:
            m_eq, info, ier, mesg = fsolve(equation, m_guess, full_output=True)
            if ier == 1:
                return float(m_eq[0])
        except Exception:
            pass

        # Fixed-point iteration fallback
        m = m_guess
        for _ in range(1000):
            m_new = self.map_function(m, h)
            if abs(m_new - m) < 1e-10:
                return m_new
            m = m_new
        return m

    def susceptibility(self, h: float = 0.0, delta_h: float = 1e-5) -> float:
        """Static susceptibility χ = ∂m*/∂h via central finite differences."""
        m_plus = self.find_equilibrium_magnetization(h + delta_h)
        m_minus = self.find_equilibrium_magnetization(h - delta_h)
        return (m_plus - m_minus) / (2 * delta_h)

    def susceptibility_local(self, m: float, h: float,
                             delta: float = 1e-6) -> float:
        """Local susceptibility ∂f/∂h evaluated at (m, h)."""
        m_plus = self.map_function(m, h + delta)
        m_minus = self.map_function(m, h - delta)
        return (m_plus - m_minus) / (2 * delta)


# ============================================================================
# Section 1.1 — Classical limit (Γ → 0)
# ============================================================================

params_classical = TFIMParameters(J=1.0, z=4, Gamma=0.0, beta=1.0,
                                  h0=0.0, h1=0.0, omega=0.0)
model_classical = TFIMMarketModel(params_classical)

beta_zJ = params_classical.beta * params_classical.zJ


def find_classical_fixed_point(beta_zJ, m0=0.5, tol=1e-10, max_iter=1000):
    """Fixed point of m = tanh(β zJ m) by direct iteration."""
    m = m0
    for _ in range(max_iter):
        m_new = np.tanh(beta_zJ * m)
        if abs(m_new - m) < tol:
            return m_new
        m = m_new
    return m


m_classical_analytical = (find_classical_fixed_point(beta_zJ, m0=0.9)
                          if beta_zJ > 1.0 else 0.0)
m_numerical = model_classical.find_equilibrium_magnetization(h=0.0, m_guess=0.5)

print(f"Classical limit: β·zJ = {beta_zJ:.2f}")
print(f"  analytical m* = {m_classical_analytical:.8f}")
print(f"  numerical  m* = {m_numerical:.8f}")
print(f"  relative error = "
      f"{abs(m_numerical - m_classical_analytical)/m_classical_analytical*100:.2e}%")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

m_range = np.linspace(-1, 1, 500)
f_classical = np.tanh(beta_zJ * m_range)
f_numerical = np.array([model_classical.map_function(m, 0) for m in m_range])

axes[0].plot(m_range, f_classical, 'b-', linewidth=2,
             label=r'Classical Ising: $\tanh(\beta zJ m)$')
axes[0].plot(m_range, f_numerical, 'r--', linewidth=2,
             label=r'TFIM model ($\Gamma=0$)')
axes[0].plot(m_range, m_range, 'k:', linewidth=1, alpha=0.5, label='Identity')
axes[0].plot(m_classical_analytical, m_classical_analytical, 'go', markersize=12,
             label=f'Fixed point: $m^*={m_classical_analytical:.4f}$', zorder=5)
axes[0].set_xlabel(r'$m_n$')
axes[0].set_ylabel(r'$m_{n+1}$')
axes[0].set_title(r'Classical Limit Validation ($\Gamma = 0$)')
axes[0].legend()
axes[0].set_xlim(-1.1, 1.1)
axes[0].set_ylim(-1.1, 1.1)

_, m_series = model_classical.iterate(n_steps=50, m0=0.1, n_transient=0)
axes[1].plot(model_classical.time, m_series, 'b-o', markersize=4, linewidth=1.5)
axes[1].axhline(m_classical_analytical, color='r', linestyle='--',
                label=f'Equilibrium: $m^*={m_classical_analytical:.4f}$')
axes[1].axhline(-m_classical_analytical, color='r', linestyle='--', alpha=0.5)
axes[1].set_xlabel('Time (steps)')
axes[1].set_ylabel(r'Magnetization $m(t)$')
axes[1].set_title(r'Convergence to Equilibrium (from $m_0=0.1$)')
axes[1].legend()
axes[1].set_ylim(-1.1, 1.1)

plt.tight_layout()
plt.show()


# ============================================================================
# Section 1.2 — Paramagnetic limit (Γ >> zJ)
# ============================================================================

params_paramagnetic = TFIMParameters(J=1.0, z=4, Gamma=20.0, beta=2.0,
                                     h0=0.0, h1=0.0, omega=0.0)
model_paramag = TFIMMarketModel(params_paramagnetic)

m_eq_no_field = model_paramag.find_equilibrium_magnetization(h=0.0, m_guess=0.9)

h_values = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
m_values = np.array([model_paramag.find_equilibrium_magnetization(h=h)
                     for h in h_values])
coeffs = np.polyfit(h_values, m_values, 1)
chi_linear = coeffs[0]

m_fitted = np.polyval(coeffs, h_values)
ss_res = np.sum((m_values - m_fitted)**2)
ss_tot = np.sum((m_values - np.mean(m_values))**2)
r_squared = 1 - ss_res / ss_tot

print(f"\nParamagnetic limit: Γ/zJ = "
      f"{params_paramagnetic.Gamma/params_paramagnetic.zJ:.1f}")
print(f"  m*(h=0) = {m_eq_no_field:.2e}")
print(f"  linear susceptibility χ = {chi_linear:.6f}, R² = {r_squared:.8f}")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

h_plot = np.linspace(-1, 1, 100)
m_plot = np.array([model_paramag.find_equilibrium_magnetization(h=h)
                   for h in h_plot])

axes[0].plot(h_plot, m_plot, 'b-', linewidth=2, label='TFIM model')
axes[0].plot(h_plot, chi_linear * h_plot + coeffs[1], 'r--', linewidth=1.5,
             label=f'Linear fit: $m = {chi_linear:.4f}\\,h$')
axes[0].axhline(0, color='k', linestyle=':', alpha=0.3)
axes[0].axvline(0, color='k', linestyle=':', alpha=0.3)
axes[0].set_xlabel(r'External field $h$')
axes[0].set_ylabel(r'Magnetization $m$')
axes[0].set_title(f'Paramagnetic Response '
                  f'($\\Gamma = {params_paramagnetic.Gamma}$, '
                  f'$zJ = {params_paramagnetic.zJ}$)')
axes[0].legend()

params_paramag_osc = TFIMParameters(J=1.0, z=4, Gamma=20.0, beta=2.0,
                                    h0=0.0, h1=0.3, omega=0.2)
model_paramag_osc = TFIMMarketModel(params_paramag_osc)
_, m_osc = model_paramag_osc.iterate(n_steps=200, m0=0.0, n_transient=50)
h_series = [params_paramag_osc.external_field(t) for t in model_paramag_osc.time]

ax2 = axes[1]
ax2.plot(model_paramag_osc.time, m_osc, 'b-', linewidth=1.5,
         label=r'Magnetization $m(t)$')
ax2_twin = ax2.twinx()
ax2_twin.plot(model_paramag_osc.time, h_series, 'r--', linewidth=1, alpha=0.7,
              label=r'Field $h(t)$')
ax2.set_xlabel('Time (steps)')
ax2.set_ylabel(r'Magnetization $m(t)$', color='b')
ax2_twin.set_ylabel(r'External field $h(t)$', color='r')
ax2.set_title('Response to an Oscillating Field (Paramagnetic Regime)')
ax2.tick_params(axis='y', labelcolor='b')
ax2_twin.tick_params(axis='y', labelcolor='r')

lines1, labels1 = ax2.get_legend_handles_labels()
lines2, labels2 = ax2_twin.get_legend_handles_labels()
ax2.legend(lines1 + lines2, labels1 + labels2, loc='upper right')

plt.tight_layout()
plt.show()


# ============================================================================
# Section 1.3 — Quantum phase transition: m(Γ), χ(Γ), phase diagram
# ============================================================================

J = 1.0
z = 4
zJ = z * J

Gamma_range = np.linspace(0.01, 10.0, 200)
beta_values = [1.0, 2.0, 5.0, 10.0, 50.0]

results = {}
critical_points = {}

for beta in beta_values:
    m_values = []
    chi_values = []
    for Gamma in Gamma_range:
        params = TFIMParameters(J=J, z=z, Gamma=Gamma, beta=beta,
                                h0=0, h1=0, omega=0)
        model = TFIMMarketModel(params)
        m_eq = model.find_equilibrium_magnetization(h=0.0, m_guess=0.9)
        m_values.append(abs(m_eq))
        chi_values.append(model.susceptibility(h=0.0))

    results[beta] = {'Gamma': Gamma_range,
                     'm': np.array(m_values),
                     'chi': np.array(chi_values)}

    m_arr = np.array(m_values)
    idx_critical = np.where(m_arr < 0.1)[0]
    critical_points[beta] = (Gamma_range[idx_critical[0]]
                             if len(idx_critical) > 0 else Gamma_range[-1])

print(f"\nQuantum phase transition: theoretical Γc = zJ = {zJ}")
for beta in beta_values:
    print(f"  β = {beta:5.1f}: Γc ≈ {critical_points[beta]:.2f}")

fig = plt.figure(figsize=(16, 12))
gs = GridSpec(2, 2, figure=fig, hspace=0.3, wspace=0.3)

ax1 = fig.add_subplot(gs[0, 0])
colors = plt.cm.coolwarm(np.linspace(0, 1, len(beta_values)))
for beta, color in zip(beta_values, colors):
    ax1.plot(results[beta]['Gamma'], results[beta]['m'],
             color=color, linewidth=2, label=f'β = {beta}')
ax1.axvline(zJ, color='k', linestyle='--', linewidth=1.5,
            label=f'$\\Gamma_c(T=0) = zJ = {zJ}$')
ax1.axhline(0, color='gray', linestyle=':', alpha=0.5)
ax1.set_xlabel(r'Transverse Field $\Gamma$')
ax1.set_ylabel(r'Magnetization $|m|$')
ax1.set_title('Phase Transition: Magnetization vs Transverse Field')
ax1.legend(loc='upper right')
ax1.set_xlim(0, 10)
ax1.set_ylim(-0.05, 1.05)

ax2 = fig.add_subplot(gs[0, 1])
for beta, color in zip(beta_values, colors):
    chi_clipped = np.clip(results[beta]['chi'], 0, 50)
    ax2.plot(results[beta]['Gamma'], chi_clipped,
             color=color, linewidth=2, label=f'β = {beta}')
ax2.axvline(zJ, color='k', linestyle='--', linewidth=1.5,
            label=f'$\\Gamma_c = {zJ}$')
ax2.set_xlabel(r'Transverse Field $\Gamma$')
ax2.set_ylabel(r'Susceptibility $\chi = \partial m / \partial h$')
ax2.set_title('Susceptibility Divergence at Criticality')
ax2.legend(loc='upper right')
ax2.set_xlim(0, 10)

ax3 = fig.add_subplot(gs[1, 0])
beta_dense = np.linspace(0.5, 50, 100)
Gamma_c_line = []
for beta in beta_dense:
    for Gamma in np.linspace(0.1, 8, 100):
        params = TFIMParameters(J=J, z=z, Gamma=Gamma, beta=beta,
                                h0=0, h1=0, omega=0)
        model = TFIMMarketModel(params)
        m_eq = abs(model.find_equilibrium_magnetization(h=0.0, m_guess=0.9))
        if m_eq < 0.05:
            Gamma_c_line.append(Gamma)
            break
    else:
        Gamma_c_line.append(8.0)

T_line = 1.0 / beta_dense

ax3.fill_betweenx(T_line, 0, Gamma_c_line, alpha=0.3, color='blue',
                  label='Ordered Phase (Herding)')
ax3.fill_betweenx(T_line, Gamma_c_line, 10, alpha=0.3, color='red',
                  label='Disordered Phase (Efficient)')
ax3.plot(Gamma_c_line, T_line, 'k-', linewidth=2, label='Critical Line')
ax3.axvline(zJ, color='gray', linestyle='--', alpha=0.5)
ax3.set_xlabel(r'Transverse Field $\Gamma$')
ax3.set_ylabel(r'Temperature $T = 1/\beta$')
ax3.set_title('Market Phase Diagram')
ax3.legend(loc='upper right')
ax3.set_xlim(0, 8)
ax3.set_ylim(0, 2)

ax4 = fig.add_subplot(gs[1, 1])
betas = list(critical_points.keys())
Gammas_c = list(critical_points.values())
ax4.plot(betas, Gammas_c, 'bo-', markersize=10, linewidth=2)
ax4.axhline(zJ, color='r', linestyle='--', linewidth=1.5,
            label=f'$\\Gamma_c(T=0) = zJ = {zJ}$')
ax4.set_xlabel(r'Inverse Temperature $\beta = 1/T$')
ax4.set_ylabel(r'Estimated Critical Point $\Gamma_c$')
ax4.set_title(r'Convergence of $\Gamma_c$ as $T \to 0$')
ax4.legend()
ax4.set_xlim(0, max(betas) + 5)

plt.tight_layout()
plt.show()


# ============================================================================
# Section 1.4 — Dynamics in three regimes
# ============================================================================

n_steps = 500
n_transient = 200
beta = 5.0
h0 = 0.0
h1 = 0.2
omega = 0.15

regimes = {
    'Ordered (Γ=1.0)':    TFIMParameters(J=1.0, z=4, Gamma=1.0, beta=beta,
                                         h0=h0, h1=h1, omega=omega),
    'Critical (Γ=4.0)':   TFIMParameters(J=1.0, z=4, Gamma=4.0, beta=beta,
                                         h0=h0, h1=h1, omega=omega),
    'Disordered (Γ=8.0)': TFIMParameters(J=1.0, z=4, Gamma=8.0, beta=beta,
                                         h0=h0, h1=h1, omega=omega),
}

fig, axes = plt.subplots(3, 3, figsize=(16, 12))

for idx, (regime_name, params) in enumerate(regimes.items()):
    model = TFIMMarketModel(params)
    time, mag = model.iterate(n_steps=n_steps, m0=0.5, n_transient=n_transient)
    returns = model.compute_returns(method='difference')
    lyap = model.compute_lyapunov_exponent(n_steps=10000, m0=0.5,
                                           n_transient=1000)

    print(f"  {regime_name}: λ = {lyap:.4f}, "
          f"<m> = {np.mean(mag):.4f}, <|r|> = {np.mean(model.volatility):.6f}")

    axes[idx, 0].plot(time, mag, 'b-', alpha=0.8, linewidth=0.8)
    axes[idx, 0].axhline(0, color='k', linestyle='--', alpha=0.3)
    axes[idx, 0].set_ylabel(r'$m(t)$')
    axes[idx, 0].set_title(f'{regime_name}\n$\\lambda = {lyap:.3f}$')
    axes[idx, 0].set_ylim(-1.1, 1.1)

    axes[idx, 1].plot(time[1:], returns, 'g-', alpha=0.7, linewidth=0.8)
    axes[idx, 1].axhline(0, color='k', linestyle='--', alpha=0.3)
    axes[idx, 1].set_ylabel(r'$r(t) = \Delta m$')
    axes[idx, 1].set_title(f'Returns\n$\\sigma_r = {np.std(returns):.4f}$')

    axes[idx, 2].hist(returns, bins=50, density=True, alpha=0.7,
                      color='purple', edgecolor='black')
    x_gauss = np.linspace(returns.min(), returns.max(), 100)
    gauss_fit = norm.pdf(x_gauss, loc=np.mean(returns), scale=np.std(returns))
    axes[idx, 2].plot(x_gauss, gauss_fit, 'r-', linewidth=2, label='Gaussian')
    kurt = kurtosis(returns, fisher=True)
    axes[idx, 2].set_ylabel('Density')
    axes[idx, 2].set_title(f'Return Distribution\nKurtosis = {kurt:.2f}')
    axes[idx, 2].legend()

for ax in axes[2, :]:
    ax.set_xlabel('Time (steps)')
axes[2, 2].set_xlabel('Return')

plt.tight_layout()
plt.show()


# ============================================================================
# Section 2 — Bifurcation and Lyapunov analysis
# ============================================================================

def compute_bifurcation_diagram(param_name: str, param_range: np.ndarray,
                                base_params: dict,
                                n_iterations: int = 100000,
                                n_transient: int = 10000,
                                n_plot: int = 500,
                                m0: float = 0.5
                                ) -> Tuple[np.ndarray, np.ndarray]:
    """Bifurcation sweep iterated in parallel over the parameter axis.

    All values of the swept parameter advance simultaneously through the map
    via numpy broadcasting, replacing the original O(n_params * n_iter) Python
    double loop. The output ordering (param-major, time-minor) is identical to
    the scalar reference implementation, and the per-element arithmetic agrees
    with the scalar version to within one ULP.
    """
    pr = np.asarray(param_range, dtype=float)
    n_params = len(pr)
    eps = 1e-12

    J = float(base_params['J'])
    z = float(base_params['z'])
    zJ = z * J
    beta = float(base_params['beta'])
    h0 = float(base_params['h0'])
    h1 = np.full(n_params, base_params['h1'], dtype=float)
    omega_p = np.full(n_params, base_params['omega'], dtype=float)
    Gamma = np.full(n_params, base_params['Gamma'], dtype=float)

    if param_name == 'Gamma':
        Gamma = pr.copy()
    elif param_name == 'h1':
        h1 = pr.copy()
    elif param_name == 'omega':
        omega_p = pr.copy()
    else:
        raise ValueError(f"Unsupported sweep parameter: '{param_name}'.")

    Gamma_sq = Gamma**2
    m = np.full(n_params, m0, dtype=float)

    def step(m_arr, n):
        h_n = h0 + h1 * np.cos(omega_p * n)
        h_eff = h_n + zJ * m_arr
        omega = np.sqrt(h_eff**2 + Gamma_sq + eps)
        return (h_eff / omega) * np.tanh(0.5 * beta * omega)

    for n in range(n_transient):
        m = step(m, n)

    collected = np.empty((n_plot, n_params), dtype=float)
    for i in range(n_plot):
        m = step(m, n_transient + i)
        collected[i] = m

    all_params = np.repeat(pr, n_plot)
    all_m = collected.T.reshape(-1)
    return all_params, all_m


def _lyapunov_vectorized(Gamma_arr: np.ndarray, h1_arr: np.ndarray,
                         base_params: dict,
                         n_steps: int, n_transient: int) -> np.ndarray:
    """Largest Lyapunov exponent for many (Γ, h₁) pairs in parallel.

    Used both by the 2D Γ–h₁ map and by the 1D profile sweeps. Trajectories
    advance simultaneously through the map; per-element arithmetic matches the
    scalar reference to within one ULP.
    """
    G = np.asarray(Gamma_arr, dtype=float)
    h1 = np.asarray(h1_arr, dtype=float)
    if G.shape != h1.shape:
        raise ValueError("Gamma_arr and h1_arr must have the same shape.")
    n_pts = G.size
    Gamma_sq = G**2
    eps = 1e-12

    J = float(base_params.get('J', 1.0))
    z = float(base_params.get('z', 4))
    zJ = z * J
    beta = float(base_params['beta'])
    h0 = float(base_params.get('h0', 0.0))
    omega_p = float(base_params['omega'])

    m = np.full(n_pts, 0.5, dtype=float)
    lyap_sum = np.zeros(n_pts)
    count = np.zeros(n_pts, dtype=np.int64)

    for n in range(n_steps + n_transient):
        h_n = h0 + h1 * np.cos(omega_p * n)
        h_eff = h_n + zJ * m
        omega = np.sqrt(h_eff**2 + Gamma_sq + eps)

        if n >= n_transient:
            omega_cb = omega**3
            tanh_term = np.tanh(0.5 * beta * omega)
            sech2_term = 1.0 - tanh_term**2
            term1 = (zJ * Gamma_sq / omega_cb) * tanh_term
            term2 = (h_eff / omega) * (0.5 * beta * zJ * h_eff / omega) * sech2_term
            df = term1 + term2

            absdf = np.abs(df)
            mask = absdf > eps
            lyap_sum[mask] += np.log(absdf[mask])
            count[mask] += 1

        m = (h_eff / omega) * np.tanh(0.5 * beta * omega)

    return np.where(count > 0, lyap_sum / np.maximum(count, 1), 0.0)


def compute_lyapunov_map(Gamma_range: np.ndarray, h1_range: np.ndarray,
                         base_params: dict,
                         n_iterations: int = 50000,
                         n_transient: int = 5000) -> np.ndarray:
    """Two-dimensional Lyapunov map λ(Γ, h₁) computed by parallel iteration."""
    H1, GG = np.meshgrid(h1_range, Gamma_range, indexing='ij')
    lyap_flat = _lyapunov_vectorized(GG.reshape(-1), H1.reshape(-1),
                                     base_params, n_iterations, n_transient)
    return lyap_flat.reshape(len(h1_range), len(Gamma_range))


def classify_dynamics(lyapunov: float, tolerance: float = 0.01) -> str:
    """Classification of dynamics based on the sign of λ."""
    if lyapunov < -tolerance:
        return 'Stable'
    elif lyapunov > tolerance:
        return 'Chaotic'
    return 'Marginal'


# --- Bifurcation diagram: m vs Γ ---------------------------------------------

base_params_bifurc = {'J': 1.0, 'z': 4, 'beta': 5.0,
                      'h0': 0.0, 'h1': 0.5, 'omega': 0.5, 'Gamma': 1.0}

Gamma_range_bif = np.linspace(0.1, 8.0, 400)
Gamma_vals, m_vals = compute_bifurcation_diagram(
    param_name='Gamma', param_range=Gamma_range_bif,
    base_params=base_params_bifurc,
    n_iterations=100000, n_transient=10000, n_plot=200, m0=0.5)

fig, ax = plt.subplots(figsize=(14, 8))
ax.scatter(Gamma_vals, m_vals, s=0.1, c='darkblue', alpha=0.3, rasterized=True)
Gamma_c_bif = base_params_bifurc['z'] * base_params_bifurc['J']
ax.axvline(Gamma_c_bif, color='red', linestyle='--', linewidth=1.5,
           label=f'$\\Gamma_c = zJ = {Gamma_c_bif}$')
ax.set_xlabel(r'Transverse Field $\Gamma$', fontsize=14)
ax.set_ylabel(r'Magnetization $m$', fontsize=14)
ax.set_title(f'Bifurcation Diagram: $m$ vs $\\Gamma$\n'
             f'($\\beta = {base_params_bifurc["beta"]}$, '
             f'$h_1 = {base_params_bifurc["h1"]}$, '
             f'$\\omega = {base_params_bifurc["omega"]}$)', fontsize=14)
ax.legend(loc='upper right', fontsize=12)
ax.set_xlim(Gamma_range_bif[0], Gamma_range_bif[-1])
ax.set_ylim(-1.1, 1.1)
plt.tight_layout()
plt.show()

# --- Bifurcation diagram: m vs h1 --------------------------------------------

base_params_h1 = {'J': 1.0, 'z': 4, 'beta': 5.0,
                  'h0': 0.0, 'h1': 0.0, 'omega': 0.5, 'Gamma': 3.5}
h1_range_bif = np.linspace(0.0, 2.0, 400)
h1_vals, m_vals_h1 = compute_bifurcation_diagram(
    param_name='h1', param_range=h1_range_bif,
    base_params=base_params_h1,
    n_iterations=100000, n_transient=10000, n_plot=200, m0=0.5)

fig, ax = plt.subplots(figsize=(14, 8))
ax.scatter(h1_vals, m_vals_h1, s=0.1, c='darkgreen', alpha=0.3, rasterized=True)
ax.set_xlabel(r'News Amplitude $h_1$', fontsize=14)
ax.set_ylabel(r'Magnetization $m$', fontsize=14)
ax.set_title(f'Bifurcation Diagram: $m$ vs $h_1$\n'
             f'($\\Gamma = {base_params_h1["Gamma"]}$, '
             f'$\\beta = {base_params_h1["beta"]}$, '
             f'$\\omega = {base_params_h1["omega"]}$)', fontsize=14)
ax.set_xlim(h1_range_bif[0], h1_range_bif[-1])
ax.set_ylim(-1.1, 1.1)
plt.tight_layout()
plt.show()

# --- High-resolution bifurcation diagram (route to chaos) -------------------

base_params_chaos = {'J': 1.0, 'z': 4, 'beta': 8.0,
                     'h0': 0.0, 'h1': 0.0, 'omega': 2.0, 'Gamma': 2.0}
h1_range_fine = np.linspace(0.0, 3.0, 600)

h1_fine, m_fine = compute_bifurcation_diagram(
    param_name='h1', param_range=h1_range_fine,
    base_params=base_params_chaos,
    n_iterations=100000, n_transient=10000, n_plot=300, m0=0.1)

fig, axes = plt.subplots(2, 1, figsize=(14, 12))
axes[0].scatter(h1_fine, m_fine, s=0.05, c='purple', alpha=0.4, rasterized=True)
axes[0].set_xlabel(r'News Amplitude $h_1$', fontsize=14)
axes[0].set_ylabel(r'Magnetization $m$', fontsize=14)
axes[0].set_title(f'Bifurcation Diagram: Route to Chaos\n'
                  f'($\\beta = {base_params_chaos["beta"]}$, '
                  f'$\\Gamma = {base_params_chaos["Gamma"]}$, '
                  f'$\\omega = {base_params_chaos["omega"]}$)', fontsize=14)
axes[0].set_xlim(0, 3)
axes[0].set_ylim(-1.1, 1.1)

h1_bins = np.linspace(0, 3, 30)
variance_per_bin = []
for i in range(len(h1_bins) - 1):
    mask = (h1_fine >= h1_bins[i]) & (h1_fine < h1_bins[i + 1])
    variance_per_bin.append(np.var(m_fine[mask]) if np.sum(mask) > 0 else 0)

max_var_idx = np.argmax(variance_per_bin)
zoom_center = (h1_bins[max_var_idx] + h1_bins[max_var_idx + 1]) / 2
zoom_width = 0.8
mask_zoom = ((h1_fine >= zoom_center - zoom_width / 2) &
             (h1_fine <= zoom_center + zoom_width / 2))

axes[1].scatter(h1_fine[mask_zoom], m_fine[mask_zoom], s=0.1,
                c='darkred', alpha=0.5, rasterized=True)
axes[1].set_xlabel(r'News Amplitude $h_1$', fontsize=14)
axes[1].set_ylabel(r'Magnetization $m$', fontsize=14)
axes[1].set_title(f'Zoom: High-complexity region '
                  f'($h_1 \\approx {zoom_center:.2f}$)', fontsize=14)
axes[1].set_xlim(zoom_center - zoom_width / 2, zoom_center + zoom_width / 2)
plt.tight_layout()
plt.show()

# --- Lyapunov heatmap λ(Γ, h1) ----------------------------------------------

base_params_lyap = {'J': 1.0, 'z': 4, 'beta': 6.0, 'h0': 0.0,
                    'omega': 1.0, 'Gamma': 1.0, 'h1': 0.0}

n_Gamma = 60
n_h1 = 60
Gamma_range_lyap = np.linspace(0.5, 6.0, n_Gamma)
h1_range_lyap = np.linspace(0.0, 2.5, n_h1)

lyapunov_map = compute_lyapunov_map(
    Gamma_range=Gamma_range_lyap, h1_range=h1_range_lyap,
    base_params=base_params_lyap,
    n_iterations=30000, n_transient=3000)

print(f"\nLyapunov map: λ ∈ [{np.min(lyapunov_map):.4f}, "
      f"{np.max(lyapunov_map):.4f}], "
      f"chaotic fraction = {100*np.mean(lyapunov_map > 0):.1f}%")

fig, axes = plt.subplots(1, 2, figsize=(16, 7))
extent = [Gamma_range_lyap[0], Gamma_range_lyap[-1],
          h1_range_lyap[0], h1_range_lyap[-1]]
vmax = min(max(abs(np.min(lyapunov_map)), abs(np.max(lyapunov_map))), 1.0)

im1 = axes[0].imshow(lyapunov_map, extent=extent, origin='lower',
                     aspect='auto', cmap='RdBu_r', vmin=-vmax, vmax=vmax)
Gamma_grid, h1_grid = np.meshgrid(Gamma_range_lyap, h1_range_lyap)
axes[0].contour(Gamma_grid, h1_grid, lyapunov_map, levels=[0],
                colors='black', linewidths=2, linestyles='--')
axes[0].axvline(base_params_lyap['z'], color='white', linestyle=':',
                linewidth=1.5, alpha=0.7)
axes[0].set_xlabel(r'Transverse Field $\Gamma$', fontsize=14)
axes[0].set_ylabel(r'News Amplitude $h_1$', fontsize=14)
axes[0].set_title(r'Lyapunov Exponent Map $\lambda(\Gamma, h_1)$', fontsize=14)
plt.colorbar(im1, ax=axes[0], label=r'Lyapunov Exponent $\lambda$')

chaos_mask = (lyapunov_map > 0).astype(float)
im2 = axes[1].imshow(chaos_mask, extent=extent, origin='lower',
                     aspect='auto', cmap='coolwarm', vmin=0, vmax=1)
axes[1].contour(Gamma_grid, h1_grid, lyapunov_map, levels=[0],
                colors='black', linewidths=2)
axes[1].axvline(base_params_lyap['z'], color='white', linestyle=':',
                linewidth=1.5, alpha=0.7)
axes[1].set_xlabel(r'Transverse Field $\Gamma$', fontsize=14)
axes[1].set_ylabel(r'News Amplitude $h_1$', fontsize=14)
axes[1].set_title('Dynamical Phase Map\n(Blue: Stable, Red: Chaotic)',
                  fontsize=14)
legend_elements = [Patch(facecolor='blue', label=r'Stable ($\lambda < 0$)'),
                   Patch(facecolor='red', label=r'Chaotic ($\lambda > 0$)')]
axes[1].legend(handles=legend_elements, loc='upper right')
plt.tight_layout()
plt.show()

# --- Phase space inspection at three reference points -----------------------

points = {
    'Stable':   {'Gamma': 5.0, 'h1': 0.5},
    'Boundary': {'Gamma': 3.0, 'h1': 1.5},
    'Chaotic':  {'Gamma': 2.0, 'h1': 2.0},
}

fig, axes = plt.subplots(3, 3, figsize=(16, 12))
for idx, (regime, point) in enumerate(points.items()):
    params = TFIMParameters(J=1.0, z=4, beta=6.0, h0=0.0, omega=1.0,
                            Gamma=point['Gamma'], h1=point['h1'])
    model = TFIMMarketModel(params)
    time, mag = model.iterate(n_steps=1000, m0=0.5, n_transient=5000)
    returns = model.compute_returns(method='difference')
    lyap = model.compute_lyapunov_exponent(n_steps=20000, m0=0.5,
                                           n_transient=2000)

    print(f"  {regime}: Γ={point['Gamma']}, h₁={point['h1']}, "
          f"λ={lyap:.4f} → {classify_dynamics(lyap)}")

    axes[idx, 0].plot(time[:500], mag[:500], 'b-', linewidth=0.8)
    axes[idx, 0].set_ylabel(r'$m(t)$')
    axes[idx, 0].set_title(f'{regime}: $\\Gamma={point["Gamma"]}$, '
                           f'$h_1={point["h1"]}$\n$\\lambda = {lyap:.3f}$')
    axes[idx, 0].set_ylim(-1.1, 1.1)

    axes[idx, 1].scatter(mag[:-1], mag[1:], s=1, alpha=0.5, c='darkgreen')
    axes[idx, 1].plot([-1, 1], [-1, 1], 'r--', alpha=0.3)
    axes[idx, 1].set_xlabel(r'$m_n$')
    axes[idx, 1].set_ylabel(r'$m_{n+1}$')
    axes[idx, 1].set_title('Phase Space')
    axes[idx, 1].set_xlim(-1.1, 1.1)
    axes[idx, 1].set_ylim(-1.1, 1.1)
    axes[idx, 1].set_aspect('equal')

    axes[idx, 2].hist(mag, bins=50, density=True, alpha=0.7,
                      color='purple', edgecolor='black')
    axes[idx, 2].set_xlabel(r'$m$')
    axes[idx, 2].set_ylabel('Density')
    kurt = kurtosis(mag, fisher=True)
    axes[idx, 2].set_title(f'Distribution (Kurtosis = {kurt:.2f})')

axes[2, 0].set_xlabel('Time (steps)')
plt.tight_layout()
plt.show()

# --- Lyapunov profiles -------------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

profile_base_params = {'J': 1.0, 'z': 4, 'beta': 6.0, 'h0': 0.0, 'omega': 1.0}

h1_fixed_values = [0.5, 1.0, 1.5, 2.0]
Gamma_profile = np.linspace(0.5, 6.0, 80)
for h1_fixed in h1_fixed_values:
    h1_arr = np.full_like(Gamma_profile, h1_fixed)
    lyap_profile = _lyapunov_vectorized(
        Gamma_profile, h1_arr, profile_base_params,
        n_steps=15000, n_transient=2000)
    axes[0].plot(Gamma_profile, lyap_profile, linewidth=2,
                 label=f'$h_1 = {h1_fixed}$')

axes[0].axhline(0, color='black', linestyle='--', linewidth=1)
axes[0].axvline(4.0, color='gray', linestyle=':', alpha=0.5,
                label=r'$\Gamma_c = zJ$')
axes[0].set_xlabel(r'Transverse Field $\Gamma$', fontsize=14)
axes[0].set_ylabel(r'Lyapunov Exponent $\lambda$', fontsize=14)
axes[0].set_title(r'Profile $\lambda(\Gamma)$ for different $h_1$', fontsize=14)
axes[0].legend()
axes[0].set_xlim(Gamma_profile[0], Gamma_profile[-1])

Gamma_fixed_values = [1.5, 2.5, 3.5, 4.5]
h1_profile = np.linspace(0.0, 2.5, 80)
for Gamma_fixed in Gamma_fixed_values:
    Gamma_arr = np.full_like(h1_profile, Gamma_fixed)
    lyap_profile = _lyapunov_vectorized(
        Gamma_arr, h1_profile, profile_base_params,
        n_steps=15000, n_transient=2000)
    axes[1].plot(h1_profile, lyap_profile, linewidth=2,
                 label=f'$\\Gamma = {Gamma_fixed}$')

axes[1].axhline(0, color='black', linestyle='--', linewidth=1)
axes[1].set_xlabel(r'News Amplitude $h_1$', fontsize=14)
axes[1].set_ylabel(r'Lyapunov Exponent $\lambda$', fontsize=14)
axes[1].set_title(r'Profile $\lambda(h_1)$ for different $\Gamma$', fontsize=14)
axes[1].legend()
axes[1].set_xlim(h1_profile[0], h1_profile[-1])

plt.tight_layout()
plt.show()


# ============================================================================
# Section 3 — Hybrid return generator and stylised facts
# ============================================================================

class HybridReturnGenerator:
    """Hybrid generator coupling TFIM dynamics to a stochastic volatility process."""

    def __init__(self, tfim_model: TFIMMarketModel):
        self.model = tfim_model

    def generate(self, n_steps: int = 100000, n_transient: int = 10000,
                 m0: float = 0.5,
                 sigma_base: float = 0.01,
                 alpha_chi: float = 2.0,
                 gamma_vol: float = 0.5,
                 beta_vol: float = 0.95,
                 nu_innovations: float = 5.0,
                 jump_prob: float = 0.02,
                 jump_scale: float = 5.0) -> Dict[str, np.ndarray]:
        """Generate price/return series driven by the TFIM magnetisation.

        The instantaneous variance combines (i) a baseline level σ_base, (ii) a
        susceptibility-amplification factor 1 + α χ, and (iii) a persistent
        log-volatility AR(1) process. Innovations are Student-t with optional
        Poisson-distributed jumps to generate heavy tails.
        """
        _, mag = self.model.iterate(n_steps=n_steps, m0=m0,
                                    n_transient=n_transient)
        n = len(mag)

        chi = np.zeros(n)
        for i in range(n):
            h_i = self.model.params.external_field(i + n_transient)
            chi[i] = abs(self.model.susceptibility_local(mag[i], h_i))

        chi_norm = chi / (np.mean(chi) + 1e-10)

        v = np.zeros(n)
        eta = np.random.randn(n) * np.sqrt(1 - beta_vol**2)
        for i in range(1, n):
            v[i] = beta_vol * v[i - 1] + eta[i]

        sigma = sigma_base * (1 + alpha_chi * chi_norm) * np.exp(gamma_vol * v)
        sigma = np.clip(sigma, 1e-6, 0.5)

        epsilon_t = student_t.rvs(df=nu_innovations, size=n)
        epsilon_t = epsilon_t / np.std(epsilon_t)
        jumps = (np.random.binomial(1, jump_prob, n)
                 * np.random.randn(n) * jump_scale)
        epsilon = epsilon_t + jumps

        returns = sigma * epsilon
        log_prices = np.cumsum(returns)
        prices = 100 * np.exp(log_prices)

        return {'magnetization': mag, 'susceptibility': chi,
                'volatility': np.abs(returns), 'sigma': sigma,
                'returns': returns, 'prices': prices}


# --- Statistical analysis primitives ----------------------------------------

def dfa(series: np.ndarray, n_min: int = 16, n_max: int = None,
        n_points: int = 20) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """DFA-1: returns scales, fluctuations, Hurst exponent H and its error."""
    N = len(series)
    if n_max is None:
        n_max = N // 4

    y = np.cumsum(series - np.mean(series))
    scales = np.unique(np.logspace(np.log10(n_min), np.log10(n_max),
                                   n_points).astype(int))
    flucts = []
    valid_scales = []

    for n in scales:
        n_seg = N // n
        if n_seg < 4:
            continue
        F2 = []
        for i in range(n_seg):
            seg = y[i*n:(i+1)*n]
            x = np.arange(n)
            p = np.polyfit(x, seg, 1)
            F2.append(np.mean((seg - np.polyval(p, x))**2))
        flucts.append(np.sqrt(np.mean(F2)))
        valid_scales.append(n)

    scales = np.array(valid_scales)
    flucts = np.array(flucts)
    log_n = np.log10(scales)
    log_F = np.log10(flucts)
    p, cov = np.polyfit(log_n, log_F, 1, cov=True)
    return scales, flucts, p[0], np.sqrt(cov[0, 0])


def ccdf(data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Empirical CCDF of |data|."""
    data_abs = np.abs(data)
    sorted_data = np.sort(data_abs)[::-1]
    n = len(sorted_data)
    return sorted_data, np.arange(1, n + 1) / n


def fit_power_law(data: np.ndarray,
                  x_min_pct: float = 90) -> Tuple[float, float]:
    """Hill MLE for the tail exponent above the x_min_pct-th percentile."""
    data_abs = np.abs(data)
    x_min = np.percentile(data_abs, x_min_pct)
    tail = data_abs[data_abs >= x_min]
    n = len(tail)
    if n < 10:
        return np.nan, np.nan
    alpha = 1 + n / np.sum(np.log(tail / x_min))
    return alpha, (alpha - 1) / np.sqrt(n)


def acf_fft(series: np.ndarray, max_lag: int = 200) -> np.ndarray:
    """Autocorrelation up to max_lag computed via FFT."""
    n = len(series)
    s = series - np.mean(series)
    fft_size = 2 ** int(np.ceil(np.log2(2 * n - 1)))
    f = np.fft.fft(s, fft_size)
    acf = np.fft.ifft(f * np.conj(f)).real
    acf = acf[:max_lag + 1] / acf[0]
    return acf


def fit_acf_decay(acf: np.ndarray, lag_min: int = 5,
                  lag_max: int = None) -> Tuple[float, float]:
    """Power-law fit ACF(τ) ~ τ^(-γ) with adaptive window."""
    if lag_max is None:
        threshold = 0.02
        significant = np.where(acf[lag_min:] > threshold)[0]
        if len(significant) > 10:
            lag_max = lag_min + min(significant[-1], 200)
        else:
            lag_max = min(100, len(acf) - 1)
    lag_max = min(lag_max, len(acf) - 1)

    lags = np.arange(lag_min, lag_max)
    vals = acf[lag_min:lag_max]
    mask = vals > 0.01
    if np.sum(mask) < 5:
        return np.nan, 0.0

    log_lag = np.log10(lags[mask])
    log_acf = np.log10(vals[mask])
    weights = 1.0 / np.sqrt(lags[mask])
    weights = weights / np.sum(weights)

    mean_x = np.sum(weights * log_lag)
    mean_y = np.sum(weights * log_acf)
    cov_xy = np.sum(weights * (log_lag - mean_x) * (log_acf - mean_y))
    var_x = np.sum(weights * (log_lag - mean_x)**2)

    if var_x < 1e-10:
        return np.nan, 0.0

    slope = cov_xy / var_x
    intercept = mean_y - slope * mean_x
    fitted = slope * log_lag + intercept
    ss_res = np.sum((log_acf - fitted)**2)
    ss_tot = np.sum((log_acf - np.mean(log_acf))**2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
    return -slope, r2


# --- Generation of return series across the three regimes -------------------

n_steps = 150000
n_transient = 15000
beta = 6.0
h1 = 1.5
omega = 1.0

gen_params_base = {
    'sigma_base': 0.008,
    'alpha_chi': 3.0,
    'gamma_vol': 0.4,
    'beta_vol': 0.97,
    'nu_innovations': 4.5,
}

# Per-regime adjustments calibrated to recover the target stylised facts.
regime_adjustments = {
    'Ordered':    {'jump_prob': 0.002, 'jump_scale': 1.0,
                   'beta_vol': 0.985, 'nu_innovations': 6.0},
    'Critical':   {'jump_prob': 0.008, 'jump_scale': 2.8,
                   'beta_vol': 0.994, 'nu_innovations': 4.5},
    'Disordered': {'jump_prob': 0.008, 'jump_scale': 2.8,
                   'beta_vol': 0.993, 'nu_innovations': 4.5},
}

regimes = {
    'Ordered':    {'Gamma': 2.0, 'color': '#1f77b4', 'desc': 'Γ/Γc = 0.5'},
    'Critical':   {'Gamma': 4.0, 'color': '#2ca02c', 'desc': 'Γ/Γc = 1.0'},
    'Disordered': {'Gamma': 6.0, 'color': '#d62728', 'desc': 'Γ/Γc = 1.5'},
}

results = {}
for name, cfg in regimes.items():
    params = TFIMParameters(J=1.0, z=4, beta=beta, h0=0.0, h1=h1, omega=omega,
                            Gamma=cfg['Gamma'])
    model = TFIMMarketModel(params)
    generator = HybridReturnGenerator(model)
    gen_params = {**gen_params_base, **regime_adjustments[name]}
    data = generator.generate(n_steps=n_steps, n_transient=n_transient,
                              **gen_params)
    r = data['returns']
    stats = {'mean': np.mean(r), 'std': np.std(r),
             'kurtosis': kurtosis(r, fisher=True), 'skewness': skew(r)}
    results[name] = {'data': data, 'stats': stats,
                     'color': cfg['color'], 'Gamma': cfg['Gamma']}
    print(f"  {name} (Γ={cfg['Gamma']}): "
          f"kurtosis={stats['kurtosis']:.2f}, skewness={stats['skewness']:.3f}")

# --- Time series figure ------------------------------------------------------

fig, axes = plt.subplots(3, 3, figsize=(16, 11))
n_show = 3000

for idx, (name, res) in enumerate(results.items()):
    d = res['data']
    c = res['color']

    axes[0, idx].plot(d['prices'][:n_show], color=c, linewidth=0.8)
    axes[0, idx].set_ylabel('p(t)')
    axes[0, idx].set_title(f"{name}")

    axes[1, idx].plot(d['returns'][:n_show], color=c, linewidth=0.3, alpha=0.8)
    axes[1, idx].axhline(0, color='k', linewidth=0.5)
    axes[1, idx].set_ylabel('r(t)')
    axes[1, idx].set_ylim(-0.2, 0.2)

    axes[2, idx].plot(d['volatility'][:n_show], color=c, linewidth=0.3, alpha=0.8)
    axes[2, idx].set_ylabel('|r(t)|')
    axes[2, idx].set_xlabel('n')

plt.suptitle('Time Series - Quantum Ising Model', fontsize=14, y=1.01)
plt.tight_layout()
plt.show()

# --- Heavy-tail analysis -----------------------------------------------------

fig, axes = plt.subplots(2, 3, figsize=(16, 10))

for idx, (name, res) in enumerate(results.items()):
    r = res['data']['returns']
    c = res['color']
    k = res['stats']['kurtosis']
    r_norm = (r - np.mean(r)) / np.std(r)

    ax1 = axes[0, idx]
    bins = np.linspace(-8, 8, 80)
    ax1.hist(r_norm, bins=bins, density=True, alpha=0.7, color=c,
             edgecolor='white')
    x = np.linspace(-8, 8, 200)
    ax1.plot(x, norm.pdf(x), 'k--', linewidth=2, label='Gaussian')
    ax1.set_yscale('log')
    ax1.set_ylim(1e-5, 1)
    ax1.set_xlim(-8, 8)
    ax1.set_xlabel(r'Return ($\sigma$)')
    ax1.set_ylabel('Density')
    ax1.set_title(f'{name} - Return Distribution')
    ax1.legend()

    ax2 = axes[1, idx]
    x_cc, y_cc = ccdf(r_norm)
    ax2.loglog(x_cc, y_cc, 'o', color=c, markersize=2, alpha=0.5)

    alpha, alpha_err = fit_power_law(r_norm)
    if not np.isnan(alpha):
        x_min = np.percentile(np.abs(r_norm), 90)
        idx_min = np.argmin(np.abs(x_cc - x_min))
        x_fit = np.logspace(np.log10(x_min), np.log10(x_cc[0]), 50)
        y_fit = y_cc[idx_min] * (x_fit / x_min)**(-(alpha - 1))
        ax2.loglog(x_fit, y_fit, 'k-', linewidth=2,
                   label=f'$\\alpha$ = {alpha:.2f}')

    x_g = np.logspace(-0.5, 1, 50)
    ax2.loglog(x_g, 2*(1 - norm.cdf(x_g)), 'r:', linewidth=1.5, alpha=0.7,
               label='Gaussian')
    ax2.set_xlabel(r'|Return| ($\sigma$)')
    ax2.set_ylabel(r'$P(|R| > x)$')
    ax2.set_title(f'{name} - Tail Survival Function')
    ax2.legend()
    ax2.set_xlim(0.3, 10)
    ax2.set_ylim(1e-5, 1)

    res['alpha'] = alpha

plt.tight_layout()
plt.show()

print("\nSimulated heavy-tail summary:")
for name, res in results.items():
    print(f"  {name}: kurtosis = {res['stats']['kurtosis']:.1f}, "
          f"α = {res['alpha']:.2f}")

# --- Long memory: DFA --------------------------------------------------------

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
hurst = {}

for idx, (name, res) in enumerate(results.items()):
    r = res['data']['returns']
    v = res['data']['volatility']
    c = res['color']

    n_r, F_r, H_r, H_r_err = dfa(r, n_min=16, n_points=20)
    n_v, F_v, H_v, H_v_err = dfa(v, n_min=16, n_points=20)
    hurst[name] = {'H_r': H_r, 'H_r_err': H_r_err,
                   'H_v': H_v, 'H_v_err': H_v_err}
    print(f"  {name}: H(r) = {H_r:.3f} ± {H_r_err:.3f}, "
          f"H(|r|) = {H_v:.3f} ± {H_v_err:.3f}")

    ax1 = axes[0, idx]
    ax1.loglog(n_r, F_r, 'o', color=c, markersize=6)
    log_n = np.log10(n_r)
    fit = 10**(H_r * log_n + (np.log10(F_r[0]) - H_r * log_n[0]))
    ax1.loglog(n_r, fit, 'k--', linewidth=2, label=f'H = {H_r:.3f}')
    ref = F_r[0] * (n_r / n_r[0])**0.5
    ax1.loglog(n_r, ref, ':', color='gray', alpha=0.7, label='H = 0.5 (reference)')
    ax1.set_xlabel('n')
    ax1.set_ylabel('F(n)')
    ax1.set_title(f'{name}: Returns DFA')
    ax1.legend()

    ax2 = axes[1, idx]
    ax2.loglog(n_v, F_v, 's', color=c, markersize=6)
    log_n = np.log10(n_v)
    fit = 10**(H_v * log_n + (np.log10(F_v[0]) - H_v * log_n[0]))
    ax2.loglog(n_v, fit, 'k--', linewidth=2, label=f'H = {H_v:.3f}')
    ref = F_v[0] * (n_v / n_v[0])**0.5
    ax2.loglog(n_v, ref, ':', color='gray', alpha=0.7, label='H = 0.5 (reference)')
    ax2.set_xlabel('n')
    ax2.set_ylabel('F(n)')
    ax2.set_title(f'{name}: Volatility DFA')
    ax2.legend()

plt.tight_layout()
plt.show()

# --- Volatility clustering: ACF ---------------------------------------------

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
max_lag = 500
acf_data = {}

for idx, (name, res) in enumerate(results.items()):
    r = res['data']['returns']
    v = res['data']['volatility']
    c = res['color']

    acf_r = acf_fft(r, max_lag)
    acf_v = acf_fft(v, max_lag)
    lags = np.arange(len(acf_r))

    ax1 = axes[0, idx]
    ax1.bar(lags[1:60], acf_r[1:60], color=c, alpha=0.7, width=0.8)
    ax1.axhline(0, color='k', linewidth=0.5)
    ci = 1.96 / np.sqrt(len(r))
    ax1.axhline(ci, color='r', linestyle='--', alpha=0.5)
    ax1.axhline(-ci, color='r', linestyle='--', alpha=0.5)
    ax1.set_xlabel('Lag')
    ax1.set_ylabel('ACF(r)')
    ax1.set_title(f'{name} Regime: Returns')
    ax1.set_xlim(0, 60)
    ax1.set_ylim(-0.1, 0.15)

    ax2 = axes[1, idx]
    mask = (lags > 0) & (acf_v > 0)
    ax2.loglog(lags[mask], acf_v[mask], 'o', color=c, markersize=3, alpha=0.6,
               label='Data')

    gamma, r2 = fit_acf_decay(acf_v, lag_min=5)
    if not np.isnan(gamma) and r2 > 0.3:
        l_fit = np.logspace(0.7, 2.2, 50)
        a_fit = acf_v[5] * (l_fit / 5)**(-gamma)
        # Decay-time τ for the legend label
        tau = (acf_v[5])**(1/gamma) * 5 if gamma > 0 else np.nan
        ax2.loglog(l_fit, a_fit, 'k--', linewidth=2,
                   label=f'$\\tau$ = {1/gamma:.1f}' if gamma > 0
                   else f'$\\gamma$ = {gamma:.2f}')

    ax2.set_xlabel('Lag')
    ax2.set_ylabel('ACF(|r|)')
    ax2.set_title(f'{name} Regime: Volatility Autocorrelation Function')
    ax2.legend()
    ax2.set_xlim(1, 300)
    ax2.set_ylim(1e-3, 1)

    acf_data[name] = {'gamma': gamma, 'r2': r2}

plt.tight_layout()
plt.show()

print("\nVolatility ACF decay exponent γ:")
for name, a in acf_data.items():
    print(f"  {name}: γ = {a['gamma']:.3f} (R² = {a['r2']:.2f})")


# ============================================================================
# Section 4 — Susceptibility, critical exponents and stress test
# ============================================================================

class SusceptibilityAnalyzer:
    """Equilibrium susceptibility χ = ∂m/∂h of the mean-field TFIM."""

    def __init__(self, J: float = 1.0, z: int = 4, beta: float = 6.0):
        self.J = J
        self.z = z
        self.beta = beta
        self.zJ = z * J
        self.Gamma_c = self.zJ
        self._epsilon = 1e-12

    def magnetization_eq(self, m: float, Gamma: float, h: float = 0.0) -> float:
        h_eff = h + self.zJ * m
        omega = np.sqrt(h_eff**2 + Gamma**2 + self._epsilon)
        if Gamma < self._epsilon:
            return np.tanh(self.beta * h_eff)
        return (h_eff / omega) * np.tanh(0.5 * self.beta * omega)

    def find_equilibrium(self, Gamma: float, h: float = 0.0,
                         m0: float = 0.5, tol: float = 1e-10,
                         max_iter: int = 10000) -> float:
        m = m0
        for _ in range(max_iter):
            m_new = self.magnetization_eq(m, Gamma, h)
            if abs(m_new - m) < tol:
                return m_new
            m = m_new
        return m

    def susceptibility(self, Gamma: float, h: float = 0.0,
                       delta_h: float = 1e-6) -> float:
        m_plus = self.find_equilibrium(Gamma, h + delta_h)
        m_minus = self.find_equilibrium(Gamma, h - delta_h)
        return (m_plus - m_minus) / (2 * delta_h)

    def susceptibility_theoretical(self, Gamma: float) -> float:
        """Approximate analytical susceptibility at h = 0."""
        m_eq = self.find_equilibrium(Gamma)
        h_eff = self.zJ * m_eq
        omega = np.sqrt(h_eff**2 + Gamma**2 + self._epsilon)
        sech2 = 1.0 / np.cosh(0.5 * self.beta * omega)**2

        if abs(omega) < self._epsilon:
            return self.beta

        numerator = (1.0 / omega) * np.tanh(0.5 * self.beta * omega)
        numerator += (h_eff**2 / omega**3) * (
            0.5 * self.beta * sech2
            - np.tanh(0.5 * self.beta * omega) / omega)
        denominator = 1 - self.zJ * numerator
        if abs(denominator) < self._epsilon:
            return 1e6
        return numerator / denominator

    def scan_susceptibility(self, Gamma_values: np.ndarray,
                            h: float = 0.0) -> np.ndarray:
        chi_values = np.zeros_like(Gamma_values)
        for i, Gamma in enumerate(Gamma_values):
            chi_values[i] = self.susceptibility(Gamma, h)
        return chi_values


analyzer = SusceptibilityAnalyzer(J=1.0, z=4, beta=6.0)

Gamma_values = np.linspace(0.1, 8.0, 200)
Gamma_ratio = Gamma_values / analyzer.Gamma_c
chi_values = analyzer.scan_susceptibility(Gamma_values)
m_eq_values = np.array([analyzer.find_equilibrium(G) for G in Gamma_values])

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

ax1 = axes[0]
ax1.plot(Gamma_ratio, m_eq_values, 'b-', linewidth=2)
ax1.axvline(1.0, color='red', linestyle='--', linewidth=1.5, label='Γ = Γc')
ax1.axhline(0, color='gray', linestyle=':', alpha=0.5)
ax1.fill_between(Gamma_ratio, m_eq_values, alpha=0.3)
ax1.set_xlabel('Γ/Γc')
ax1.set_ylabel('Magnetization m')
ax1.set_title('Equilibrium Magnetization')
ax1.legend()
ax1.set_xlim(0, 2)

ax2 = axes[1]
ax2.plot(Gamma_ratio, chi_values, 'g-', linewidth=2)
ax2.axvline(1.0, color='red', linestyle='--', linewidth=1.5, label='Γ = Γc')
ax2.fill_between(Gamma_ratio, chi_values, alpha=0.3, color='green')
ax2.set_xlabel('Γ/Γc')
ax2.set_ylabel('Susceptibility χ')
ax2.set_title('Susceptibility (linear scale)')
ax2.legend()
ax2.set_xlim(0, 2)

ax3 = axes[2]
ax3.semilogy(Gamma_ratio, chi_values, 'g-', linewidth=2)
ax3.axvline(1.0, color='red', linestyle='--', linewidth=1.5, label='Γ = Γc')
ax3.set_xlabel('Γ/Γc')
ax3.set_ylabel('Susceptibility χ (log)')
ax3.set_title('Susceptibility (log scale)')
ax3.legend()
ax3.set_xlim(0, 2)

plt.tight_layout()
plt.show()

idx_max = np.argmax(chi_values)
print(f"\nSusceptibility maximum at Γ/Γc = {Gamma_ratio[idx_max]:.3f}, "
      f"χ_max = {chi_values[idx_max]:.2f}")

# --- Critical exponents (γ on both sides of Γc) -----------------------------

delta_ordered = np.logspace(-3, -0.5, 50)
Gamma_ordered = analyzer.Gamma_c * (1 - delta_ordered)
chi_ordered = analyzer.scan_susceptibility(Gamma_ordered)

delta_disordered = np.logspace(-3, -0.5, 50)
Gamma_disordered = analyzer.Gamma_c * (1 + delta_disordered)
chi_disordered = analyzer.scan_susceptibility(Gamma_disordered)


def power_law(x, A, gamma):
    return A * np.power(x, -gamma)


mask_ord = (chi_ordered > 0) & np.isfinite(chi_ordered)
mask_dis = (chi_disordered > 0) & np.isfinite(chi_disordered)

try:
    popt_ord, _ = curve_fit(power_law, delta_ordered[mask_ord],
                            chi_ordered[mask_ord], p0=[1.0, 1.0], maxfev=5000)
    A_ord, gamma_ord = popt_ord
except Exception:
    A_ord, gamma_ord = np.nan, np.nan

try:
    popt_dis, _ = curve_fit(power_law, delta_disordered[mask_dis],
                            chi_disordered[mask_dis], p0=[1.0, 1.0], maxfev=5000)
    A_dis, gamma_dis = popt_dis
except Exception:
    A_dis, gamma_dis = np.nan, np.nan

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax1 = axes[0]
ax1.loglog(delta_ordered[mask_ord], chi_ordered[mask_ord], 'bo',
           markersize=5, alpha=0.7, label='Data')
if not np.isnan(gamma_ord):
    x_fit = np.logspace(-3, -0.5, 100)
    ax1.loglog(x_fit, power_law(x_fit, A_ord, gamma_ord), 'r-', linewidth=2,
               label=f'Fit: γ = {gamma_ord:.3f}')
ax1.set_xlabel('|1 - Γ/Γc|')
ax1.set_ylabel('χ')
ax1.set_title('Ordered Regime (Γ < Γc)')
ax1.legend()

ax2 = axes[1]
ax2.loglog(delta_disordered[mask_dis], chi_disordered[mask_dis], 'go',
           markersize=5, alpha=0.7, label='Data')
if not np.isnan(gamma_dis):
    x_fit = np.logspace(-3, -0.5, 100)
    ax2.loglog(x_fit, power_law(x_fit, A_dis, gamma_dis), 'r-', linewidth=2,
               label=f'Fit: γ = {gamma_dis:.3f}')
ax2.set_xlabel('|Γ/Γc - 1|')
ax2.set_ylabel('χ')
ax2.set_title('Disordered Regime (Γ > Γc)')
ax2.legend()

plt.tight_layout()
plt.show()

print(f"\nCritical exponents (mean-field prediction γ = 1):")
print(f"  ordered side    γ = {gamma_ord:.3f}")
print(f"  disordered side γ = {gamma_dis:.3f}")
print(f"  average         γ = {(gamma_ord + gamma_dis)/2:.3f}")


# --- Stress test: gradual approach to the critical point --------------------

def simulate_stress_test(analyzer, n_steps=500, Gamma_start=2.0,
                         Gamma_end=4.0, h_noise_scale=0.05):
    """Simulate the system as Γ moves toward Γc under random news shocks."""
    Gamma_traj = np.linspace(Gamma_start, Gamma_end, n_steps)
    h_shocks = np.random.randn(n_steps) * h_noise_scale

    m_traj = np.zeros(n_steps)
    chi_traj = np.zeros(n_steps)
    response_traj = np.zeros(n_steps)

    for t in range(n_steps):
        Gamma_t = Gamma_traj[t]
        h_t = h_shocks[t]
        chi_traj[t] = analyzer.susceptibility(Gamma_t)
        m_traj[t] = analyzer.find_equilibrium(Gamma_t, h=h_t)
        response_traj[t] = chi_traj[t] * abs(h_t)

    return {'time': np.arange(n_steps), 'Gamma': Gamma_traj,
            'Gamma_ratio': Gamma_traj / analyzer.Gamma_c,
            'm': m_traj, 'chi': chi_traj,
            'h_shocks': h_shocks, 'response': response_traj}


stress_results = simulate_stress_test(analyzer, n_steps=500,
                                      Gamma_start=2.0, Gamma_end=5.5,
                                      h_noise_scale=0.03)

fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True)
t = stress_results['time']
Gamma_ratio = stress_results['Gamma_ratio']

ax1 = axes[0]
ax1.plot(t, Gamma_ratio, 'k-', linewidth=2)
ax1.axhline(1.0, color='red', linestyle='--', linewidth=1.5, alpha=0.7)
ax1.fill_between(t, Gamma_ratio, 1.0, where=(Gamma_ratio < 1),
                 alpha=0.3, color='blue', label='Ordered')
ax1.fill_between(t, Gamma_ratio, 1.0, where=(Gamma_ratio > 1),
                 alpha=0.3, color='orange', label='Disordered')
ax1.set_ylabel('Γ/Γc')
ax1.set_title('Transverse-Field Trajectory')
ax1.legend(loc='upper left')

ax2 = axes[1]
ax2.plot(t, stress_results['m'], 'b-', linewidth=1.5)
ax2.axhline(0, color='gray', linestyle=':', alpha=0.5)
ax2.set_ylabel('Magnetization m')
ax2.set_title('Market Sentiment')

ax3 = axes[2]
ax3.plot(t, stress_results['chi'], 'g-', linewidth=2)
ax3.fill_between(t, stress_results['chi'], alpha=0.3, color='green')
chi_threshold = np.percentile(stress_results['chi'], 90)
ax3.axhline(chi_threshold, color='red', linestyle='--', linewidth=1.5,
            label=f'Alert threshold (p90 = {chi_threshold:.1f})')
danger_zone = stress_results['chi'] > chi_threshold
ax3.fill_between(t, stress_results['chi'], chi_threshold,
                 where=danger_zone, alpha=0.5, color='red')
ax3.set_ylabel('Susceptibility χ')
ax3.set_title('Early Warning Indicator')
ax3.legend(loc='upper left')

ax4 = axes[3]
ax4.bar(t, stress_results['response'], width=1, alpha=0.7, color='purple')
ax4.set_ylabel('Response |χ·h|')
ax4.set_xlabel('Time')
ax4.set_title('Shock Response Magnitude')

plt.tight_layout()
plt.show()

print(f"\nStress test: χ ∈ [{np.min(stress_results['chi']):.2f}, "
      f"{np.max(stress_results['chi']):.2f}], "
      f"amplification = "
      f"{np.max(stress_results['chi'])/np.min(stress_results['chi']):.1f}x")


# --- Early warning system and shock response --------------------------------

class EarlyWarningSystem:
    """Susceptibility-based alert classification (low / medium / high)."""

    def __init__(self, analyzer, chi_low=2.0, chi_high=5.0):
        self.analyzer = analyzer
        self.chi_low = chi_low
        self.chi_high = chi_high
        self.history = []

    def get_alert_level(self, chi: float) -> str:
        if chi < self.chi_low:
            return 'LOW'
        elif chi < self.chi_high:
            return 'MEDIUM'
        return 'HIGH'

    def assess_market(self, Gamma: float) -> dict:
        chi = self.analyzer.susceptibility(Gamma)
        m = self.analyzer.find_equilibrium(Gamma)
        Gamma_ratio = Gamma / self.analyzer.Gamma_c
        assessment = {
            'Gamma': Gamma, 'Gamma_ratio': Gamma_ratio,
            'magnetization': m, 'susceptibility': chi,
            'distance_to_critical': abs(1 - Gamma_ratio),
            'alert_level': self.get_alert_level(chi),
            'regime': 'Ordered' if Gamma_ratio < 1 else 'Disordered',
        }
        self.history.append(assessment)
        return assessment

    def print_assessment(self, assessment: dict):
        print(f"  alert={assessment['alert_level']:<6} "
              f"regime={assessment['regime']:<10} "
              f"Γ/Γc={assessment['Gamma_ratio']:.3f}  "
              f"χ={assessment['susceptibility']:.2f}  "
              f"m={assessment['magnetization']:.3f}")


ews = EarlyWarningSystem(analyzer, chi_low=2.0, chi_high=8.0)

scenarios = [
    ('Bull market (strong order)', 2.0),
    ('Transition',                  3.5),
    ('Near critical',               3.9),
    ('Critical point',              4.0),
    ('Post-crisis',                 5.0),
    ('Bear market (disorder)',      6.0),
]

print("\nEarly warning assessment:")
for name, Gamma in scenarios:
    print(f" {name}")
    ews.print_assessment(ews.assess_market(Gamma))


def simulate_shock_response(analyzer, Gamma, h_shock=-0.5, n_steps=100):
    """Response of m(t) to a transient negative shock applied to h(t)."""
    m_eq = analyzer.find_equilibrium(Gamma)
    chi = analyzer.susceptibility(Gamma)

    t = np.arange(n_steps)
    m = np.zeros(n_steps)
    h = np.zeros(n_steps)

    shock_time = 20
    shock_duration = 10
    h[shock_time:shock_time + shock_duration] = h_shock

    m[0] = m_eq
    params = TFIMParameters(J=1.0, z=4, beta=analyzer.beta, Gamma=Gamma)
    model = TFIMMarketModel(params)
    for i in range(1, n_steps):
        m[i] = model.map_function(m[i - 1], h[i - 1])

    return t, m, h, chi


regimes_shock = {
    'Ordered (Γ=2)':            2.0,
    'Near critical (Γ=3.8)':    3.8,
    'Critical (Γ=4)':           4.0,
    'Disordered (Γ=6)':         6.0,
}

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()
colors_shock = ['#1f77b4', '#ff7f0e', '#d62728', '#2ca02c']
shock_responses = {}

for idx, (name, Gamma) in enumerate(regimes_shock.items()):
    t, m, h, chi = simulate_shock_response(analyzer, Gamma, h_shock=-0.3,
                                           n_steps=100)
    shock_responses[name] = {'t': t, 'm': m, 'h': h, 'chi': chi}

    ax = axes[idx]
    ax.plot(t, m, color=colors_shock[idx], linewidth=2, label='Magnetization')
    shock_region = h != 0
    ax.fill_between(t, ax.get_ylim()[0], ax.get_ylim()[1],
                    where=shock_region, alpha=0.2, color='red', label='Shock')
    m_eq = analyzer.find_equilibrium(Gamma)
    ax.axhline(m_eq, color='gray', linestyle='--', alpha=0.5)
    ax.set_xlabel('Time')
    ax.set_ylabel('Magnetization m')
    ax.set_title(f'{name}\nχ = {chi:.2f}')
    ax.legend(loc='lower right')
    ax.set_ylim(-0.2, 1.1)

plt.tight_layout()
plt.show()

print("\nShock-response metrics:")
print(f"  {'regime':<28} {'χ':>8} {'Δm_max':>10} {'recovery':>10}")
for name, data in shock_responses.items():
    m = data['m']
    m_eq = m[0]
    delta_m = np.min(m) - m_eq
    shock_end = 30
    recovery_threshold = m_eq - 0.1 * abs(delta_m)
    recovery_idx = np.where(m[shock_end:] > recovery_threshold)[0]
    recovery_time = recovery_idx[0] if len(recovery_idx) > 0 else np.nan
    print(f"  {name:<28} {data['chi']:>8.2f} {delta_m:>10.3f} "
          f"{recovery_time!s:>10}")


# --- Two-dimensional risk map χ(Γ, β) ---------------------------------------

Gamma_grid_2d = np.linspace(0.5, 8.0, 60)
beta_grid_2d = np.linspace(1.0, 10.0, 50)
chi_map = np.zeros((len(beta_grid_2d), len(Gamma_grid_2d)))

for i, beta in enumerate(beta_grid_2d):
    analyzer_temp = SusceptibilityAnalyzer(J=1.0, z=4, beta=beta)
    for j, Gamma in enumerate(Gamma_grid_2d):
        try:
            chi_map[i, j] = analyzer_temp.susceptibility(Gamma)
        except Exception:
            chi_map[i, j] = np.nan

chi_map = np.clip(chi_map, 0, 50)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

ax1 = axes[0]
Gamma_ratio_grid = Gamma_grid_2d / 4.0
im = ax1.pcolormesh(Gamma_ratio_grid, beta_grid_2d, chi_map,
                    cmap='hot_r', shading='auto')
ax1.axvline(1.0, color='white', linestyle='--', linewidth=2, label='Γ = Γc')
ax1.set_xlabel('Γ/Γc')
ax1.set_ylabel('β (inverse temperature)')
ax1.set_title('Susceptibility Map χ(Γ, β)')
plt.colorbar(im, ax=ax1, label='χ')
ax1.legend()

ax2 = axes[1]
levels = [1, 2, 5, 10, 20, 30]
cs = ax2.contour(Gamma_ratio_grid, beta_grid_2d, chi_map, levels=levels,
                 colors=['green', 'yellowgreen', 'yellow', 'orange',
                         'red', 'darkred'], linewidths=2)
ax2.clabel(cs, inline=True, fontsize=10, fmt='χ=%.0f')
ax2.axvline(1.0, color='black', linestyle='--', linewidth=2)
ax2.set_xlabel('Γ/Γc')
ax2.set_ylabel('β (inverse temperature)')
ax2.set_title('Risk Level Contours')
ax2.annotate('SAFE\nZONE', xy=(0.5, 2), fontsize=12, color='green',
             fontweight='bold', ha='center')
ax2.annotate('CRITICAL\nZONE', xy=(1.0, 8), fontsize=12, color='red',
             fontweight='bold', ha='center')

plt.tight_layout()
plt.show()


# ============================================================================
# Section 5 — Empirical validation (S&P 500, Ibovespa, VIX)
# ============================================================================

def download_market_data(tickers: List[str],
                         start_date: str = "2000-01-01",
                         end_date: str = "2024-12-31"
                         ) -> Dict[str, pd.DataFrame]:
    """Download daily OHLCV data from Yahoo Finance for the requested tickers."""
    data = {}
    for ticker in tickers:
        try:
            df = yf.download(ticker, start=start_date, end=end_date,
                             progress=False)
            if len(df) > 0:
                data[ticker] = df
                print(f"  {ticker}: {len(df)} obs "
                      f"({df.index[0].date()} → {df.index[-1].date()})")
        except Exception as e:
            print(f"  {ticker}: download failed ({e})")
    return data


def compute_log_returns(prices: pd.Series) -> pd.Series:
    """Daily log returns r_t = log(P_t / P_{t-1})."""
    return np.log(prices / prices.shift(1)).dropna()


def preprocess_data(raw_data: Dict[str, pd.DataFrame]
                    ) -> Dict[str, pd.DataFrame]:
    """Compute returns, volatility, drawdown and 21-day rolling volatility."""
    processed = {}
    for ticker, df in raw_data.items():
        proc = pd.DataFrame(index=df.index)
        proc['Close'] = df['Close']
        proc['Returns'] = compute_log_returns(df['Close'])
        proc['Volatility'] = proc['Returns'].abs()
        proc['CumMax'] = proc['Close'].cummax()
        proc['Drawdown'] = (proc['Close'] - proc['CumMax']) / proc['CumMax']
        proc['RollingVol'] = proc['Returns'].rolling(21).std() * np.sqrt(252)
        processed[ticker] = proc.dropna()
    return processed


tickers = ['^GSPC', '^BVSP', '^VIX']
ticker_names = {'^GSPC': 'S&P 500', '^BVSP': 'Ibovespa', '^VIX': 'VIX'}

raw_data = download_market_data(tickers, start_date="2000-01-01",
                                end_date="2024-12-31")
market_data = preprocess_data(raw_data)


# --- Empirical analysis primitives (English-language duplicates of Section 3) ---

def hill_estimator(data: np.ndarray,
                   x_min_pct: float = 90) -> Tuple[float, float]:
    """Hill MLE for the tail exponent above the x_min_pct-th percentile."""
    data_abs = np.abs(data)
    x_min = np.percentile(data_abs, x_min_pct)
    tail = data_abs[data_abs >= x_min]
    n = len(tail)
    if n < 10:
        return np.nan, np.nan
    alpha = 1 + n / np.sum(np.log(tail / x_min))
    return alpha, (alpha - 1) / np.sqrt(n)


def fit_acf_power_law(acf: np.ndarray, lag_min: int = 5,
                      lag_max: int = 200) -> Tuple[float, float]:
    """Power-law ACF fit for the empirical (fixed-window) variant."""
    lag_max = min(lag_max, len(acf) - 1)
    lags = np.arange(lag_min, lag_max)
    vals = acf[lag_min:lag_max]
    mask = vals > 0.01
    if np.sum(mask) < 5:
        return np.nan, 0.0

    log_lag = np.log10(lags[mask])
    log_acf = np.log10(vals[mask])
    weights = 1.0 / np.sqrt(lags[mask])
    weights = weights / np.sum(weights)
    mean_x = np.sum(weights * log_lag)
    mean_y = np.sum(weights * log_acf)
    cov_xy = np.sum(weights * (log_lag - mean_x) * (log_acf - mean_y))
    var_x = np.sum(weights * (log_lag - mean_x)**2)
    if var_x < 1e-10:
        return np.nan, 0.0
    slope = cov_xy / var_x
    intercept = mean_y - slope * mean_x
    fitted = slope * log_lag + intercept
    ss_res = np.sum((log_acf - fitted)**2)
    ss_tot = np.sum((log_acf - np.mean(log_acf))**2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
    return -slope, r2


def compute_stylized_facts(returns: np.ndarray, name: str = "") -> Dict:
    """Full set of stylised facts for a return series."""
    r = returns[~np.isnan(returns)]
    v = np.abs(r)

    stats = {'name': name, 'n_obs': len(r),
             'mean': np.mean(r), 'std': np.std(r),
             'skewness': skew(r), 'kurtosis': kurtosis(r, fisher=True)}

    alpha, alpha_err = hill_estimator(r)
    stats['alpha'] = alpha
    stats['alpha_err'] = alpha_err

    _, _, H_r, H_r_err = dfa(r, n_min=16, n_points=20)
    _, _, H_v, H_v_err = dfa(v, n_min=16, n_points=20)
    stats['H_returns'] = H_r
    stats['H_returns_err'] = H_r_err
    stats['H_volatility'] = H_v
    stats['H_volatility_err'] = H_v_err

    acf_v = acf_fft(v, max_lag=500)
    gamma, r2 = fit_acf_power_law(acf_v)
    stats['gamma_acf'] = gamma
    stats['gamma_r2'] = r2

    return stats


empirical_facts = {}
for ticker in ['^GSPC', '^BVSP']:
    if ticker in market_data:
        r = market_data[ticker]['Returns'].values
        facts = compute_stylized_facts(r, name=ticker_names[ticker])
        empirical_facts[ticker] = facts
        print(f"\n{ticker_names[ticker]}: N = {facts['n_obs']:,}, "
              f"kurtosis = {facts['kurtosis']:.2f}, "
              f"α = {facts['alpha']:.2f} ± {facts['alpha_err']:.2f}, "
              f"H(r) = {facts['H_returns']:.3f}, "
              f"H(|r|) = {facts['H_volatility']:.3f}, "
              f"γ_ACF = {facts['gamma_acf']:.3f}")

# Reference simulated values from Section 3 (used in the comparison table)
tfim_reference = {
    'Ordered':    {'kurtosis': 25.0, 'alpha': 3.2, 'H_r': 0.50,
                   'H_v': 0.72, 'gamma': 0.20},
    'Critical':   {'kurtosis': 18.0, 'alpha': 3.5, 'H_r': 0.51,
                   'H_v': 0.68, 'gamma': 0.28},
    'Disordered': {'kurtosis': 15.0, 'alpha': 3.6, 'H_r': 0.50,
                   'H_v': 0.65, 'gamma': 0.32},
}

# --- Figure 1: empirical CCDF -----------------------------------------------

colors = {'^GSPC': '#1f77b4', '^BVSP': '#2ca02c'}

fig1, axes1 = plt.subplots(1, 2, figsize=(14, 5))
for idx, ticker in enumerate(['^GSPC', '^BVSP']):
    if ticker not in market_data:
        continue
    ax = axes1[idx]
    r = market_data[ticker]['Returns'].values
    r_norm = (r - np.mean(r)) / np.std(r)

    x_cc, y_cc = ccdf(r_norm)
    ax.loglog(x_cc, y_cc, 'o', color=colors[ticker], markersize=5,
              alpha=0.3, label='Empirical')

    alpha = empirical_facts[ticker]['alpha']
    if not np.isnan(alpha):
        x_min = np.percentile(np.abs(r_norm), 90)
        idx_min = np.argmin(np.abs(x_cc - x_min))
        x_fit = np.logspace(np.log10(x_min), np.log10(x_cc[0]), 50)
        y_fit = y_cc[idx_min] * (x_fit / x_min)**(-(alpha - 1))
        ax.loglog(x_fit, y_fit, 'k-', linewidth=1.5,
                  label=f'$\\alpha$ = {alpha:.2f}')

    x_g = np.logspace(-0.5, 1.2, 50)
    ax.loglog(x_g, 2*(1 - norm.cdf(x_g)), 'r:', linewidth=1.5, alpha=0.7,
              label='Gaussian')

    ax.set_xlabel(r'|Return| ($\sigma$)', fontsize=11)
    ax.set_ylabel(r'$P(|R| > x)$', fontsize=11)
    ax.set_title(f'CCDF - {ticker_names[ticker]}',
                 fontsize=12, fontweight='bold')
    ax.legend(loc='lower left', fontsize=10)
    ax.set_xlim(0.3, 15)
    ax.set_ylim(1e-5, 1)
    ax.grid(True, alpha=0.3)

fig1.suptitle('Tail Survival Function', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('fig1_ccdf_panel.png', dpi=150, bbox_inches='tight')
plt.show()

# --- Figure 2: stylised facts comparison table -------------------------------

fig2, ax_table = plt.subplots(figsize=(10, 6))
ax_table.axis('off')

emp_ranges_tbl = {
    'Kurtosis':  (5, 50),
    'α (tail)':  (2.5, 4.5),
    'H(r)':      (0.45, 0.55),
    'H(|r|)':    (0.55, 0.90),
    'γ (ACF)':   (0.15, 0.50),
}

table_data = []
row_labels = []

for metric, rng in emp_ranges_tbl.items():
    if metric == 'Kurtosis':
        sp = empirical_facts['^GSPC']['kurtosis'] if '^GSPC' in empirical_facts else np.nan
        bv = empirical_facts['^BVSP']['kurtosis'] if '^BVSP' in empirical_facts else np.nan
    elif metric == 'α (tail)':
        sp = empirical_facts['^GSPC']['alpha'] if '^GSPC' in empirical_facts else np.nan
        bv = empirical_facts['^BVSP']['alpha'] if '^BVSP' in empirical_facts else np.nan
    elif metric == 'H(r)':
        sp = empirical_facts['^GSPC']['H_returns'] if '^GSPC' in empirical_facts else np.nan
        bv = empirical_facts['^BVSP']['H_returns'] if '^BVSP' in empirical_facts else np.nan
    elif metric == 'H(|r|)':
        sp = empirical_facts['^GSPC']['H_volatility'] if '^GSPC' in empirical_facts else np.nan
        bv = empirical_facts['^BVSP']['H_volatility'] if '^BVSP' in empirical_facts else np.nan
    else:
        sp = empirical_facts['^GSPC']['gamma_acf'] if '^GSPC' in empirical_facts else np.nan
        bv = empirical_facts['^BVSP']['gamma_acf'] if '^BVSP' in empirical_facts else np.nan

    sp_status = "✓" if rng[0] <= sp <= rng[1] else "✗"
    bv_status = "✓" if rng[0] <= bv <= rng[1] else "✗"
    table_data.append([f'{sp:.2f} {sp_status}', f'{bv:.2f} {bv_status}',
                       f'[{rng[0]:.2f} - {rng[1]:.2f}]'])
    row_labels.append(metric)

col_labels = ['S&P 500', 'Ibovespa', 'Empirical Range']
table = ax_table.table(cellText=table_data, rowLabels=row_labels,
                       colLabels=col_labels,
                       cellLoc='center', rowLoc='center', loc='center',
                       colWidths=[0.25, 0.25, 0.3])

table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1.2, 1.8)

for j in range(len(col_labels)):
    table[(0, j)].set_facecolor('#4472C4')
    table[(0, j)].set_text_props(color='white', fontweight='bold')
for i in range(len(row_labels)):
    table[(i + 1, -1)].set_facecolor('#D6DCE5')
    table[(i + 1, -1)].set_text_props(fontweight='bold')
for i in range(len(row_labels)):
    for j in range(len(col_labels)):
        table[(i + 1, j)].set_facecolor('#E9EDF4' if i % 2 == 0 else '#FFFFFF')

fig2.suptitle('Figure 2: Stylized Facts Comparison Table',
              fontsize=14, fontweight='bold', y=0.95)
fig2.text(0.5, 0.08, '✓ = Within empirical range    ✗ = Outside empirical range',
          ha='center', fontsize=10, style='italic')

plt.tight_layout()
plt.savefig('fig2_stylized_facts_table.png', dpi=150, bbox_inches='tight')
plt.show()

# --- Figure 3: DFA and volatility ACF ---------------------------------------

fig3, axes3 = plt.subplots(1, 3, figsize=(16, 5))

if '^GSPC' in market_data:
    ax = axes3[0]
    r = market_data['^GSPC']['Returns'].values
    v = np.abs(r)
    n_r, F_r, H_r, _ = dfa(r, n_min=16, n_points=20)
    ax.loglog(n_r, F_r, 'o', color=colors['^GSPC'], markersize=8,
              label=f'Returns: H = {H_r:.3f}')
    n_v, F_v, H_v, _ = dfa(v, n_min=16, n_points=20)
    ax.loglog(n_v, F_v, 's', color=colors['^GSPC'], markersize=8, alpha=0.5,
              label=f'Volatility: H = {H_v:.3f}')
    x_ref = np.array([n_r[0], n_r[-1]])
    ax.loglog(x_ref, F_r[0] * (x_ref / x_ref[0])**0.5, 'k--', alpha=0.5,
              linewidth=2, label='H = 0.5')
    ax.set_xlabel('n', fontsize=11)
    ax.set_ylabel('F(n)', fontsize=11)
    ax.set_title('DFA - S&P 500', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

if '^BVSP' in market_data:
    ax = axes3[1]
    r = market_data['^BVSP']['Returns'].values
    v = np.abs(r)
    n_r, F_r, H_r, _ = dfa(r, n_min=16, n_points=20)
    ax.loglog(n_r, F_r, 'o', color=colors['^BVSP'], markersize=8,
              label=f'Returns: H = {H_r:.3f}')
    n_v, F_v, H_v, _ = dfa(v, n_min=16, n_points=20)
    ax.loglog(n_v, F_v, 's', color=colors['^BVSP'], markersize=8, alpha=0.5,
              label=f'Volatility: H = {H_v:.3f}')
    x_ref = np.array([n_r[0], n_r[-1]])
    ax.loglog(x_ref, F_r[0] * (x_ref / x_ref[0])**0.5, 'k--', alpha=0.5,
              linewidth=2, label='H = 0.5')
    ax.set_xlabel('n', fontsize=11)
    ax.set_ylabel('Fluctuation F(n)', fontsize=11)
    ax.set_title('DFA - Ibovespa', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

ax_acf = axes3[2]
max_lag = 300
for ticker in ['^GSPC', '^BVSP']:
    if ticker not in market_data:
        continue
    v = np.abs(market_data[ticker]['Returns'].values)
    acf_v = acf_fft(v, max_lag=max_lag)
    lags = np.arange(len(acf_v))
    mask = acf_v > 0
    ax_acf.loglog(lags[mask], acf_v[mask], 'o', color=colors[ticker],
                  markersize=3, alpha=0.6, label=ticker_names[ticker])

ax_acf.set_xlabel('Lag', fontsize=11)
ax_acf.set_ylabel('ACF(|r|)', fontsize=11)
ax_acf.set_title('Volatility Autocorrelation', fontsize=12, fontweight='bold')
ax_acf.legend(fontsize=10)
ax_acf.set_xlim(1, max_lag)
ax_acf.grid(True, alpha=0.3)

fig3.suptitle('Detrended Fluctuation Analysis (DFA) and Volatility ACF',
              fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('fig3_dfa_acf_panel.png', dpi=150, bbox_inches='tight')
plt.show()

# --- Figure 4: price series and VIX -----------------------------------------

fig4, axes4 = plt.subplots(1, 3, figsize=(16, 5))

if '^GSPC' in market_data:
    ax = axes4[0]
    df = market_data['^GSPC']
    prices_norm = 100 * df['Close'] / df['Close'].iloc[0]
    ax.plot(df.index, prices_norm, color=colors['^GSPC'], linewidth=0.8)
    ax.set_xlabel('n', fontsize=11)
    ax.set_ylabel('Normalized Price (Base = 100)', fontsize=11)
    ax.set_title('Daily Price Series - S&P 500', fontsize=12, fontweight='bold')
    ax.set_yscale('log')
    ax.grid(False, alpha=0.3)
    ax.xaxis.set_major_locator(mdates.YearLocator(4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right',
             fontsize=10)

if '^BVSP' in market_data:
    ax = axes4[1]
    df = market_data['^BVSP']
    prices_norm = 100 * df['Close'] / df['Close'].iloc[0]
    ax.plot(df.index, prices_norm, color=colors['^BVSP'], linewidth=0.8)
    ax.set_xlabel('n', fontsize=11)
    ax.set_ylabel('Normalized Price (Base = 100)', fontsize=11)
    ax.set_title('Daily Price Series - Ibovespa', fontsize=12, fontweight='bold')
    ax.set_yscale('log')
    ax.grid(False, alpha=0.3)
    ax.xaxis.set_major_locator(mdates.YearLocator(4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right',
             fontsize=10)

if '^VIX' in market_data:
    ax = axes4[2]
    df_vix = market_data['^VIX']
    ax.plot(df_vix.index, df_vix['Close'], color='purple', linewidth=0.8)
    ax.axhline(20, color='green', linestyle='--', linewidth=1.5, alpha=0.7,
               label='Low vol (20)')
    ax.axhline(30, color='orange', linestyle='--', linewidth=1.5, alpha=0.7,
               label='Medium (30)')
    ax.axhline(40, color='red', linestyle='--', linewidth=1.5, alpha=0.7,
               label='High vol (40)')
    ax.set_xlabel('n', fontsize=11)
    ax.set_ylabel('VIX', fontsize=11)
    ax.set_title(r'VIX ($\Gamma$ Proxy)', fontsize=12, fontweight='bold')
    ax.legend(loc='upper right', fontsize=9)
    ax.set_ylim(0, 90)
    ax.xaxis.set_major_locator(mdates.YearLocator(4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right',
             fontsize=10)

fig4.suptitle(r'Price Series and VIX ($\Gamma$ Proxy)',
              fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('fig4_price_vix_panel.png', dpi=150, bbox_inches='tight')
plt.show()


# ============================================================================
# Section 5.1 — Market regime classification via VIX → Γ map
# ============================================================================

def compute_gamma_empirical(vix_series: pd.Series,
                            gamma_c: float = 4.0) -> pd.Series:
    """Linear map VIX → Γ_emp anchored at (12, 2.0) and (40, 6.0), clipped to [1, 10]."""
    vix_low, vix_high = 12, 40
    gamma_low, gamma_high = 2.0, 6.0
    a = (gamma_high - gamma_low) / (vix_high - vix_low)
    b = gamma_low - a * vix_low
    gamma_emp = a * vix_series + b
    return gamma_emp.clip(lower=1.0, upper=10.0)


def classify_regime(gamma: float, gamma_c: float = 4.0) -> str:
    """Regime classification based on Γ/Γc."""
    ratio = gamma / gamma_c
    if ratio < 0.8:
        return 'Ordered'
    elif ratio > 1.2:
        return 'Disordered'
    return 'Critical'


if '^VIX' in market_data and '^GSPC' in market_data:
    df_sp = market_data['^GSPC'].copy()
    df_vix = market_data['^VIX'].copy()

    common_idx = df_sp.index.intersection(df_vix.index)
    df_analysis = pd.DataFrame(index=common_idx)
    df_analysis['Returns'] = df_sp.loc[common_idx, 'Returns']
    df_analysis['VIX'] = df_vix.loc[common_idx, 'Close']
    df_analysis['Gamma_emp'] = compute_gamma_empirical(df_analysis['VIX'])
    df_analysis['Regime'] = df_analysis['Gamma_emp'].apply(classify_regime)

    regime_counts = df_analysis['Regime'].value_counts()
    print("\nVIX-based regime distribution:")
    for regime, count in regime_counts.items():
        pct = 100 * count / len(df_analysis)
        print(f"  {regime}: {count:,} days ({pct:.1f}%)")

    fig, axes = plt.subplots(3, 1, figsize=(16, 12), sharex=True)

    ax1 = axes[0]
    colors_regime = {'Ordered': 'blue', 'Critical': 'orange', 'Disordered': 'red'}
    for regime in ['Ordered', 'Critical', 'Disordered']:
        mask = df_analysis['Regime'] == regime
        ax1.scatter(df_analysis.index[mask], df_analysis['VIX'][mask],
                    c=colors_regime[regime], s=1, alpha=0.5, label=regime)
    ax1.axhline(20, color='gray', linestyle='--', alpha=0.5)
    ax1.set_ylabel('VIX')
    ax1.set_title(r'Market Regime Classification via VIX ($\Gamma$ Proxy)',
                  fontweight='bold')
    ax1.legend(loc='upper right')
    ax1.set_ylim(0, 90)

    ax2 = axes[1]
    ax2.plot(df_analysis.index, df_analysis['Gamma_emp'], 'k-',
             linewidth=0.5, alpha=0.7)
    ax2.axhline(4.0, color='red', linestyle='--', linewidth=2,
                label=r'$\Gamma_{c}$ = 4.0')
    ax2.fill_between(df_analysis.index, df_analysis['Gamma_emp'], 4.0,
                     where=(df_analysis['Gamma_emp'] < 4.0),
                     alpha=0.3, color='blue')
    ax2.fill_between(df_analysis.index, df_analysis['Gamma_emp'], 4.0,
                     where=(df_analysis['Gamma_emp'] > 4.0),
                     alpha=0.3, color='red')
    ax2.set_ylabel(r'$\Gamma_{emp}$')
    ax2.set_title(r'Empirical Transverse Field ($\Gamma$)', fontweight='bold')
    ax2.legend()
    ax2.set_ylim(1, 8)

    ax3 = axes[2]
    for regime in ['Ordered', 'Critical', 'Disordered']:
        mask = df_analysis['Regime'] == regime
        ax3.scatter(df_analysis.index[mask], df_analysis['Returns'][mask],
                    c=colors_regime[regime], s=1, alpha=0.3)
    ax3.axhline(0, color='k', linewidth=0.5)
    ax3.set_ylabel('Daily Return')
    ax3.set_xlabel('n')
    ax3.set_title('S&P 500 Returns by Regime', fontweight='bold')
    ax3.set_ylim(-0.15, 0.15)

    plt.tight_layout()
    plt.show()

    print("\nStylised facts by regime:")
    for regime in ['Ordered', 'Critical', 'Disordered']:
        mask = df_analysis['Regime'] == regime
        r = df_analysis.loc[mask, 'Returns'].values
        if len(r) > 100:
            facts = compute_stylized_facts(r, name=regime)
            print(f"  {regime}: N = {facts['n_obs']:,}, "
                  f"kurtosis = {facts['kurtosis']:.2f}, "
                  f"α = {facts['alpha']:.2f}, "
                  f"H(r) = {facts['H_returns']:.3f}, "
                  f"H(|r|) = {facts['H_volatility']:.3f}")


# ============================================================================
# Section 5.2 — Empirical susceptibility as an early warning indicator
# ============================================================================

def compute_empirical_susceptibility(returns: pd.Series,
                                     volatility_window: int = 21,
                                     baseline_window: int = 252) -> pd.Series:
    """Ratio of short-window to long-window realised variance."""
    var_realized = returns.rolling(volatility_window).var()
    var_baseline = returns.rolling(baseline_window).var()
    return var_realized / var_baseline


def identify_crashes(prices: pd.Series,
                     drawdown_threshold: float = -0.20,
                     recovery_window: int = 60) -> pd.DataFrame:
    """Identify drawdown-based crash episodes."""
    cummax = prices.cummax()
    drawdown = (prices - cummax) / cummax

    crashes = []
    in_crash = False
    crash_start = None

    for date, dd in drawdown.items():
        if dd < drawdown_threshold and not in_crash:
            in_crash = True
            crash_start = date
        elif dd > -0.05 and in_crash:
            valley_mask = (drawdown.index >= crash_start) & (drawdown.index <= date)
            valley_idx = drawdown[valley_mask].idxmin()
            crashes.append({'peak_date': crash_start,
                            'valley_date': valley_idx,
                            'recovery_date': date,
                            'max_drawdown': drawdown[valley_idx],
                            'duration_days': (valley_idx - crash_start).days})
            in_crash = False

    return pd.DataFrame(crashes)


if '^GSPC' in market_data and '^VIX' in market_data:
    df_sp = market_data['^GSPC'].copy()
    df_vix = market_data['^VIX'].copy()

    df_sp['Chi_emp'] = compute_empirical_susceptibility(df_sp['Returns'])

    common_idx = df_sp.index.intersection(df_vix.index)
    df_sp.loc[common_idx, 'VIX'] = df_vix.loc[common_idx, 'Close']

    crashes = identify_crashes(df_sp['Close'], drawdown_threshold=-0.20)
    print(f"\nIdentified {len(crashes)} drawdown episodes (>20%):")
    print(crashes[['peak_date', 'valley_date', 'max_drawdown', 'duration_days']])

    crisis_periods = {
        '2008 Subprime': ('2007-01-01', '2009-12-31', '2008-09-15'),
        '2020 COVID-19': ('2019-07-01', '2020-12-31', '2020-02-20'),
    }

    fig, axes = plt.subplots(len(crisis_periods), 3, figsize=(18, 10))

    for idx, (crisis_name, (start, end, event_date)) in enumerate(crisis_periods.items()):
        mask = (df_sp.index >= start) & (df_sp.index <= end)
        df_crisis = df_sp[mask].copy()
        if len(df_crisis) < 50:
            continue
        event_date = pd.Timestamp(event_date)

        ax1 = axes[idx, 0]
        ax1.plot(df_crisis.index, df_crisis['Close'], 'b-', linewidth=1)
        ax1.axvline(event_date, color='red', linestyle='--', linewidth=2,
                    label='Crisis onset')
        ax1.set_ylabel('Price', fontsize=11)
        ax1.set_xlabel('n', fontsize=11)
        ax1.set_title(f'S&P 500 Daily Price - {crisis_name}',
                      fontsize=12, fontweight='bold')
        ax1.legend(loc='upper right', fontsize=9)
        ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        ax1.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
        plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45, ha='right',
                 fontsize=9)

        ax2 = axes[idx, 1]
        chi = df_crisis['Chi_emp'].dropna()
        chi_p99 = chi.quantile(0.99)
        chi_max_display = max(chi_p99 * 1.1, 5.0)

        ax2.plot(chi.index, chi, 'g-', linewidth=1)
        ax2.axvline(event_date, color='red', linestyle='--', linewidth=2)

        pre_crisis = chi[chi.index < event_date]
        if len(pre_crisis) > 20:
            threshold = pre_crisis.quantile(0.90)
            ax2.axhline(threshold, color='orange', linestyle='--', alpha=0.7,
                        label=f'Alert threshold (p90 = {threshold:.2f})')
            alerts = chi[(chi > threshold) & (chi.index < event_date)]
            if len(alerts) > 0:
                first_alert = alerts.index[0]
                lead_time = (event_date - first_alert).days
                ax2.axvline(first_alert, color='orange', linestyle=':',
                            linewidth=2)
                ax2.set_title(f'{crisis_name}: $\\chi_{{emp}}$\n'
                              f'Lead time: {lead_time} days',
                              fontsize=12, fontweight='bold')
            else:
                ax2.set_title(f'{crisis_name}: $\\chi_{{emp}}$\n'
                              f'No early warning',
                              fontsize=12, fontweight='bold')
        else:
            ax2.set_title(f'{crisis_name}: $\\chi_{{emp}}$',
                          fontsize=12, fontweight='bold')

        ax2.set_ylabel(r'$\chi_{emp}$', fontsize=11)
        ax2.set_xlabel('n', fontsize=11)
        ax2.legend(loc='upper left', fontsize=9)
        ax2.set_ylim(0, chi_max_display)

        chi_actual_max = chi.max()
        if chi_actual_max > chi_max_display:
            ax2.annotate(f'Peak: {chi_actual_max:.1f}',
                         xy=(0.98, 0.98), xycoords='axes fraction',
                         ha='right', va='top', fontsize=9,
                         bbox=dict(boxstyle='round',
                                   facecolor='yellow', alpha=0.7))

        ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
        plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha='right',
                 fontsize=9)

        ax3 = axes[idx, 2]
        if 'VIX' in df_crisis.columns:
            vix = df_crisis['VIX'].dropna()
            ax3.plot(vix.index, vix, 'purple', linewidth=1)
            ax3.axvline(event_date, color='red', linestyle='--', linewidth=2)
            ax3.axhline(30, color='orange', linestyle='--', alpha=0.5,
                        label='VIX = 30')
            ax3.set_ylabel('VIX', fontsize=11)
            ax3.set_xlabel('n', fontsize=11)
            ax3.set_title(f'VIX - {crisis_name}', fontsize=12, fontweight='bold')
            ax3.legend(loc='upper right', fontsize=9)
            ax3.set_ylim(0, 90)
            ax3.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
            ax3.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
            plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45, ha='right',
                     fontsize=9)

    plt.tight_layout()
    plt.suptitle('Early Warning Indicator Analysis: 2008 vs 2020 Crises',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.savefig('fig_early_warning_corrected.png', dpi=150, bbox_inches='tight')
    plt.show()

    print("\nEarly warning quantitative analysis:")
    for crisis_name, (start, end, event_date) in crisis_periods.items():
        mask = (df_sp.index >= start) & (df_sp.index <= end)
        df_crisis = df_sp[mask].copy()
        event_date = pd.Timestamp(event_date)

        chi = df_crisis['Chi_emp'].dropna()
        pre_crisis = chi[chi.index < event_date]
        post_crisis = chi[chi.index >= event_date]

        if len(pre_crisis) > 20 and len(post_crisis) > 20:
            print(f"  {crisis_name}: "
                  f"χ pre-crisis mean = {pre_crisis.mean():.3f}, "
                  f"post-crisis max = {post_crisis.max():.3f}, "
                  f"amplification = "
                  f"{post_crisis.max() / pre_crisis.mean():.1f}x")
            threshold = pre_crisis.quantile(0.90)
            alerts_pre = pre_crisis[pre_crisis > threshold]
            if len(alerts_pre) > 0:
                first_alert = alerts_pre.index[0]
                lead_time = (event_date - first_alert).days
                print(f"    first alert: {first_alert.date()}, "
                      f"lead time: {lead_time} days")


# ============================================================================
# Section 6 — TFIM vs empirical comparison
# ============================================================================

comparison_data = []

for ticker in ['^GSPC', '^BVSP']:
    if ticker in empirical_facts:
        ef = empirical_facts[ticker]
        comparison_data.append({
            'Source': ticker_names[ticker],
            'Type': 'Empirical',
            'Kurtosis': ef['kurtosis'],
            'Alpha': ef['alpha'],
            'H_returns': ef['H_returns'],
            'H_volatility': ef['H_volatility'],
            'Gamma_ACF': ef['gamma_acf'],
        })

for regime, vals in tfim_reference.items():
    comparison_data.append({
        'Source': f'TFIM {regime}',
        'Type': 'Simulated',
        'Kurtosis': vals['kurtosis'],
        'Alpha': vals['alpha'],
        'H_returns': vals['H_r'],
        'H_volatility': vals['H_v'],
        'Gamma_ACF': vals['gamma'],
    })

comparison_data.append({
    'Source': 'Empirical Range',
    'Type': 'Reference',
    'Kurtosis': '5-50',
    'Alpha': '2.5-4.5',
    'H_returns': '0.45-0.55',
    'H_volatility': '0.55-0.90',
    'Gamma_ACF': '0.15-0.50',
})

df_comparison = pd.DataFrame(comparison_data)
print("\nStylised facts comparison table:")
print(df_comparison.to_string(index=False))


def check_in_range(value, range_str):
    try:
        low, high = map(float, range_str.split('-'))
        return low <= value <= high
    except Exception:
        return False


emp_ranges = {
    'Kurtosis':     '5-50',
    'Alpha':        '2.5-4.5',
    'H_returns':    '0.45-0.55',
    'H_volatility': '0.55-0.90',
    'Gamma_ACF':    '0.15-0.50',
}

print("\nEmpirical validation:")
for source in ['S&P 500', 'Ibovespa']:
    row = df_comparison[df_comparison['Source'] == source].iloc[0]
    print(f"  {source}:")
    for metric, rng in emp_ranges.items():
        val = row[metric]
        if isinstance(val, (int, float)) and not np.isnan(val):
            status = "✓" if check_in_range(val, rng) else "✗"
            print(f"    {metric}: {val:.2f} [{rng}] {status}")
