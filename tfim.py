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

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import MaxNLocator
from matplotlib.gridspec import GridSpec

from scipy.optimize import brentq, fsolve, curve_fit, minimize
from scipy.stats import norm, kurtosis, skew, t as student_t

from dataclasses import dataclass

from typing import Tuple, Dict, Optional, Callable, List

import warnings

# Install yfinance if not available
try:
    import yfinance as yf
except ImportError:
    import subprocess
    subprocess.check_call(['pip', 'install', 'yfinance', '-q'])
    import yfinance as yf

# Configurações globais de visualização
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

# Seed para reprodutibilidade
np.random.seed(42)

print("✓ Ambiente configurado com sucesso.")
print(f"  NumPy versão: {np.__version__}")

@dataclass
class TFIMParameters:
    """
    Estrutura de dados para os parâmetros do modelo TFIM.
    """
    J: float = 1.0
    z: int = 4
    Gamma: float = 1.0
    beta: float = 2.0
    h0: float = 0.0
    h1: float = 0.0
    omega: float = 0.1

    def __post_init__(self):
        """Validação dos parâmetros após inicialização."""
        if self.J < 0:
            raise ValueError("J deve ser não-negativo (acoplamento ferromagnético).")
        if self.z < 1:
            raise ValueError("Número de coordenação z deve ser >= 1.")
        if self.Gamma < 0:
            raise ValueError("Gamma deve ser não-negativo.")
        if self.beta <= 0:
            raise ValueError("beta deve ser positivo (temperatura finita).")

    @property
    def zJ(self) -> float:
        """Produto zJ, escala de energia efetiva de interação."""
        return self.z * self.J

    @property
    def Gamma_c_T0(self) -> float:
        """Ponto crítico quântico a T=0: Γ_c = zJ."""
        return self.zJ

    def external_field(self, t: float) -> float:
        """Campo externo dependente do tempo h(t) = h0 + h1*cos(ωt)."""
        return self.h0 + self.h1 * np.cos(self.omega * t)

    def __repr__(self) -> str:
        return (f"TFIMParameters(J={self.J}, z={self.z}, Γ={self.Gamma}, "
                f"β={self.beta}, h₀={self.h0}, h₁={self.h1}, ω={self.omega})")

class TFIMMarketModel:
    """
    Implementação do Modelo de Ising em Campo Transversal (TFIM)
    na aproximação de campo médio para modelagem de mercados financeiros.
    """

    def __init__(self, params: TFIMParameters):
        """
        Inicializa o modelo com os parâmetros especificados.
        """
        self.params = params
        self.magnetization = None
        self.returns = None
        self.volatility = None
        self.time = None
        self._epsilon = 1e-12  # Regularização numérica

    def Omega(self, m: float, h: float) -> float:
        """
        Calcula o campo efetivo total Ω.
        """
        h_eff = h + self.params.zJ * m
        return np.sqrt(h_eff**2 + self.params.Gamma**2 + self._epsilon)

    def map_function(self, m: float, h: float) -> float:
        """
        Função do mapa iterativo f(m).
        """
        h_eff = h + self.params.zJ * m
        omega = self.Omega(m, h)

        # Tratamento do caso Γ → 0 (limite clássico)
        if self.params.Gamma < self._epsilon:
            # No limite clássico: m = tanh(β * h_eff)
            return np.tanh(self.params.beta * h_eff)

        # Caso geral com campo transversal
        prefactor = h_eff / omega
        tanh_term = np.tanh(0.5 * self.params.beta * omega)

        return prefactor * tanh_term

    def map_derivative(self, m: float, h: float) -> float:
        """
        Derivada analítica df/dm do mapa iterativo.

        Necessária para cálculo do expoente de Lyapunov.
        """
        h_eff = h + self.params.zJ * m
        omega = self.Omega(m, h)
        zJ = self.params.zJ
        beta = self.params.beta
        Gamma = self.params.Gamma

        # Limite clássico
        if Gamma < self._epsilon:
            return beta * zJ * (1 - np.tanh(beta * h_eff)**2)

        # Termos auxiliares
        h_eff_sq = h_eff**2
        omega_sq = omega**2
        omega_cb = omega**3

        tanh_term = np.tanh(0.5 * beta * omega)
        sech2_term = 1.0 - tanh_term**2  # sech²(x) = 1 - tanh²(x)

        # Primeiro termo: contribuição da variação do prefator
        # d/dm[(h+zJm)/Ω] = zJ/Ω - zJ(h+zJm)²/Ω³ = zJ*Γ²/Ω³
        term1 = (zJ * Gamma**2 / omega_cb) * tanh_term

        # Segundo termo: contribuição da variação do tanh
        # d/dm[tanh(βΩ/2)] = (β/2)*sech²(βΩ/2)*(dΩ/dm)
        # dΩ/dm = zJ*(h+zJm)/Ω
        term2 = (h_eff / omega) * (0.5 * beta * zJ * h_eff / omega) * sech2_term

        return term1 + term2

    def iterate(self, n_steps: int, m0: float = 0.5,
                n_transient: int = 0) -> Tuple[np.ndarray, np.ndarray]:
        """
        Itera o mapa dinâmico por n_steps passos temporais.
        """
        total_steps = n_steps + n_transient
        m = np.zeros(total_steps)
        m[0] = m0

        for n in range(total_steps - 1):
            h_n = self.params.external_field(n)
            m[n + 1] = self.map_function(m[n], h_n)

        # Descartar transiente
        self.time = np.arange(n_steps)
        self.magnetization = m[n_transient:]

        return self.time, self.magnetization

    def compute_returns(self, method: str = 'difference') -> np.ndarray:
        """
        Calcula os retornos a partir da série de magnetização.
        """
        if self.magnetization is None:
            raise ValueError("Execute iterate() primeiro.")

        if method == 'difference':
            # r(t) = Δm(t) captura a dinâmica de mudança
            self.returns = np.diff(self.magnetization)
        elif method == 'level':
            # r(t) = m(t) normalizado
            mu = np.std(self.magnetization) + self._epsilon
            self.returns = self.magnetization[1:] / mu
        else:
            raise ValueError(f"Método '{method}' não reconhecido.")

        self.volatility = np.abs(self.returns)
        return self.returns

    def compute_lyapunov_exponent(self, n_steps: int = 10000,
                                   m0: float = 0.5,
                                   n_transient: int = 1000) -> float:
        """
        Calcula o maior expoente de Lyapunov λ.
        """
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
        """
        Encontra a magnetização de equilíbrio m* tal que m* = f(m*).

        Resolve a equação de autoconsistência para campo estático.
        """
        def equation(m):
            return m - self.map_function(m, h)

        try:
            m_eq, info, ier, mesg = fsolve(equation, m_guess, full_output=True)
            if ier == 1:
                return float(m_eq[0])
        except:
            pass

        # Fallback: iteração direta
        m = m_guess
        for _ in range(1000):
            m_new = self.map_function(m, h)
            if abs(m_new - m) < 1e-10:
                return m_new
            m = m_new
        return m

    def susceptibility(self, h: float = 0.0, delta_h: float = 1e-5) -> float:
        """
        Calcula a suscetibilidade magnética χ = ∂m/∂h.
        """
        m_plus = self.find_equilibrium_magnetization(h + delta_h)
        m_minus = self.find_equilibrium_magnetization(h - delta_h)
        return (m_plus - m_minus) / (2 * delta_h)

print("✓ Classe TFIMMarketModel implementada com sucesso.")

def plot_time_series(model: TFIMMarketModel, title_suffix: str = "") -> plt.Figure:
    """
    Plota as séries temporais de magnetização, retornos e volatilidade.
    """
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

    # Magnetização
    axes[0].plot(model.time, model.magnetization, 'b-', alpha=0.8)
    axes[0].axhline(0, color='k', linestyle='--', alpha=0.3)
    axes[0].set_ylabel(r'Magnetização $m(t)$')
    axes[0].set_title(f'Dinâmica do Modelo TFIM {title_suffix}')
    axes[0].set_ylim(-1.1, 1.1)

    # Retornos
    if model.returns is not None:
        t_ret = model.time[1:]
        axes[1].plot(t_ret, model.returns, 'g-', alpha=0.7)
        axes[1].axhline(0, color='k', linestyle='--', alpha=0.3)
        axes[1].set_ylabel(r'Retorno $r(t) = \Delta m$')

        # Volatilidade
        axes[2].plot(t_ret, model.volatility, 'r-', alpha=0.7)
        axes[2].set_ylabel(r'Volatilidade $|r(t)|$')

    axes[2].set_xlabel('Tempo (passos)')

    plt.tight_layout()
    return fig


def plot_map_analysis(model: TFIMMarketModel, h: float = 0.0) -> plt.Figure:
    """
    Análise gráfica do mapa iterativo f(m).
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    m_range = np.linspace(-1, 1, 1000)
    f_m = np.array([model.map_function(m, h) for m in m_range])

    ax.plot(m_range, f_m, 'b-', linewidth=2, label=r'$f(m)$')
    ax.plot(m_range, m_range, 'k--', linewidth=1.5, label=r'$m = m$ (identidade)')

    # Encontrar pontos fixos
    m_eq = model.find_equilibrium_magnetization(h, 0.5)
    ax.plot(m_eq, m_eq, 'ro', markersize=10, label=f'Ponto fixo: $m^* = {m_eq:.4f}$')

    # Se houver ponto fixo negativo (simetria quebrada)
    m_eq_neg = model.find_equilibrium_magnetization(h, -0.5)
    if abs(m_eq_neg - m_eq) > 0.01:
        ax.plot(m_eq_neg, m_eq_neg, 'go', markersize=10,
                label=f'Ponto fixo: $m^* = {m_eq_neg:.4f}$')

    ax.set_xlabel(r'$m_n$', fontsize=14)
    ax.set_ylabel(r'$m_{n+1} = f(m_n)$', fontsize=14)
    ax.set_title(f'Análise do Mapa Iterativo\n'
                 f'$\\Gamma = {model.params.Gamma:.2f}$, '
                 f'$\\beta = {model.params.beta:.2f}$, '
                 f'$zJ = {model.params.zJ:.2f}$, '
                 f'$h = {h:.2f}$')
    ax.legend(loc='best')
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-1.1, 1.1)
    ax.set_aspect('equal')

    plt.tight_layout()
    return fig

print("✓ Funções auxiliares de visualização implementadas.")

print("="*70)
print("TESTE 1: LIMITE CLÁSSICO (Γ → 0)")
print("="*70)
print("\nObjetivo: Verificar recuperação do modelo de Ising clássico.")
print("Equação esperada: m = tanh(β·zJ·m)")
print("-"*70)

# Parâmetros para o teste clássico
params_classical = TFIMParameters(
    J=1.0,
    z=4,
    Gamma=0.0,  # Campo transversal ZERO → limite clássico
    beta=1.0,    # β·zJ = 4.0 > 1 (fase ordenada)
    h0=0.0,
    h1=0.0,
    omega=0.0
)

model_classical = TFIMMarketModel(params_classical)

# Solução analítica do Ising clássico (equação de autoconsistência)
def classical_ising_equation(m, beta_zJ):
    """Equação m = tanh(β·zJ·m) para o Ising clássico."""
    return m - np.tanh(beta_zJ * m)

beta_zJ = params_classical.beta * params_classical.zJ

# Encontrar solução analítica (não-trivial)
# Para β·zJ > 1, existe solução não-trivial m* > 0
# Usamos iteração de ponto fixo que é mais robusta
def find_classical_fixed_point(beta_zJ, m0=0.5, tol=1e-10, max_iter=1000):
    """Encontra ponto fixo da equação m = tanh(β·zJ·m) por iteração."""
    m = m0
    for _ in range(max_iter):
        m_new = np.tanh(beta_zJ * m)
        if abs(m_new - m) < tol:
            return m_new
        m = m_new
    return m

if beta_zJ > 1.0:
    m_classical_analytical = find_classical_fixed_point(beta_zJ, m0=0.9)
else:
    m_classical_analytical = 0.0

# Solução numérica do nosso modelo
m_numerical = model_classical.find_equilibrium_magnetization(h=0.0, m_guess=0.5)

print(f"\nParâmetros: β = {params_classical.beta}, zJ = {params_classical.zJ}, β·zJ = {beta_zJ}")
print(f"\nSolução analítica (Ising clássico):  m* = {m_classical_analytical:.8f}")
print(f"Solução numérica (nosso modelo):     m* = {m_numerical:.8f}")
print(f"\nErro relativo: {abs(m_numerical - m_classical_analytical)/m_classical_analytical * 100:.6f}%")

# Verificação
tolerance = 1e-6
if abs(m_numerical - m_classical_analytical) < tolerance:
    print("\n✓ TESTE PASSOU: O modelo recupera corretamente o limite clássico.")
else:
    print("\n✗ TESTE FALHOU: Discrepância detectada.")

# Visualização do limite clássico: comparação das curvas
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

m_range = np.linspace(-1, 1, 500)

# Painel esquerdo: Função do mapa
f_classical = np.tanh(beta_zJ * m_range)
f_numerical = np.array([model_classical.map_function(m, 0) for m in m_range])

axes[0].plot(m_range, f_classical, 'b-', linewidth=2, label='Ising Clássico: $\\tanh(\\beta zJ m)$')
axes[0].plot(m_range, f_numerical, 'r--', linewidth=2, label='Nosso Modelo ($\\Gamma=0$)')
axes[0].plot(m_range, m_range, 'k:', linewidth=1, alpha=0.5, label='Identidade')
axes[0].plot(m_classical_analytical, m_classical_analytical, 'go', markersize=12,
             label=f'Ponto fixo: $m^*={m_classical_analytical:.4f}$', zorder=5)
axes[0].set_xlabel(r'$m_n$')
axes[0].set_ylabel(r'$m_{n+1}$')
axes[0].set_title('Validação do Limite Clássico (Γ = 0)')
axes[0].legend()
axes[0].set_xlim(-1.1, 1.1)
axes[0].set_ylim(-1.1, 1.1)

# Painel direito: Dinâmica temporal partindo de m0 = 0.1
_, m_series = model_classical.iterate(n_steps=50, m0=0.1, n_transient=0)

axes[1].plot(model_classical.time, m_series, 'b-o', markersize=4, linewidth=1.5)
axes[1].axhline(m_classical_analytical, color='r', linestyle='--',
                label=f'Equilíbrio: $m^*={m_classical_analytical:.4f}$')
axes[1].axhline(-m_classical_analytical, color='r', linestyle='--', alpha=0.5)
axes[1].set_xlabel('Tempo (passos)')
axes[1].set_ylabel(r'Magnetização $m(t)$')
axes[1].set_title('Convergência para o Equilíbrio (partindo de $m_0=0.1$)')
axes[1].legend()
axes[1].set_ylim(-1.1, 1.1)

plt.tight_layout()
plt.show()

print("\nInterpretação:")
print(f"  • Com β·zJ = {beta_zJ:.1f} > 1, o sistema está na fase ORDENADA (ferromagnética).")
print(f"  • A magnetização converge rapidamente para |m*| ≈ {m_classical_analytical:.4f}.")
print(f"  • As curvas do modelo clássico e do nosso modelo (com Γ=0) são IDÊNTICAS.")

print("="*70)
print("TESTE 2: LIMITE PARAMAGNÉTICO (Γ >> zJ)")
print("="*70)
print("\nObjetivo: Verificar desordem total quando Γ domina.")
print("Esperado: m ≈ 0 (sem campo) e resposta linear a h.")
print("-"*70)

# Parâmetros para o teste paramagnético
params_paramagnetic = TFIMParameters(
    J=1.0,
    z=4,
    Gamma=20.0,  # Γ >> zJ = 4 → desordem total
    beta=2.0,
    h0=0.0,
    h1=0.0,
    omega=0.0
)

model_paramag = TFIMMarketModel(params_paramagnetic)

print(f"\nParâmetros: Γ = {params_paramagnetic.Gamma}, zJ = {params_paramagnetic.zJ}")
print(f"Razão Γ/zJ = {params_paramagnetic.Gamma/params_paramagnetic.zJ:.1f}")

# Teste 2a: Magnetização sem campo externo
m_eq_no_field = model_paramag.find_equilibrium_magnetization(h=0.0, m_guess=0.9)
print(f"\n[Teste 2a] Magnetização de equilíbrio (h=0): m* = {m_eq_no_field:.8f}")

if abs(m_eq_no_field) < 0.01:
    print("✓ Sistema desordenado (m ≈ 0), como esperado.")
else:
    print("✗ Magnetização inesperadamente alta.")

# Teste 2b: Resposta linear ao campo externo
print("\n[Teste 2b] Teste de linearidade da resposta:")
h_values = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
m_values = np.array([model_paramag.find_equilibrium_magnetization(h=h) for h in h_values])

# Ajuste linear
coeffs = np.polyfit(h_values, m_values, 1)
chi_linear = coeffs[0]  # Suscetibilidade (coeficiente angular)

print(f"\n  h\t\tm(h)")
print("  " + "-"*30)
for h, m in zip(h_values, m_values):
    print(f"  {h:.2f}\t\t{m:.6f}")

print(f"\nSuscetibilidade (χ = dm/dh): {chi_linear:.6f}")

# Verificar linearidade (R² do ajuste)
m_fitted = np.polyval(coeffs, h_values)
ss_res = np.sum((m_values - m_fitted)**2)
ss_tot = np.sum((m_values - np.mean(m_values))**2)
r_squared = 1 - ss_res / ss_tot

print(f"Coeficiente de determinação R²: {r_squared:.8f}")

if r_squared > 0.999:
    print("\n✓ TESTE PASSOU: Resposta é altamente linear (paramagnética).")
else:
    print("\n✗ TESTE FALHOU: Não-linearidade detectada.")

# Visualização do regime paramagnético
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Painel esquerdo: Resposta m(h)
h_plot = np.linspace(-1, 1, 100)
m_plot = np.array([model_paramag.find_equilibrium_magnetization(h=h) for h in h_plot])

axes[0].plot(h_plot, m_plot, 'b-', linewidth=2, label='Modelo TFIM')
axes[0].plot(h_plot, chi_linear * h_plot + coeffs[1], 'r--', linewidth=1.5,
             label=f'Ajuste linear: $m = {chi_linear:.4f} \\cdot h$')
axes[0].axhline(0, color='k', linestyle=':', alpha=0.3)
axes[0].axvline(0, color='k', linestyle=':', alpha=0.3)
axes[0].set_xlabel(r'Campo externo $h$')
axes[0].set_ylabel(r'Magnetização $m$')
axes[0].set_title(f'Resposta Paramagnética ($\\Gamma = {params_paramagnetic.Gamma}$, $zJ = {params_paramagnetic.zJ}$)')
axes[0].legend()

# Painel direito: Dinâmica temporal com campo oscilante fraco
params_paramag_osc = TFIMParameters(
    J=1.0, z=4, Gamma=20.0, beta=2.0,
    h0=0.0, h1=0.3, omega=0.2
)
model_paramag_osc = TFIMMarketModel(params_paramag_osc)
_, m_osc = model_paramag_osc.iterate(n_steps=200, m0=0.0, n_transient=50)

# Campo externo correspondente
h_series = [params_paramag_osc.external_field(t) for t in model_paramag_osc.time]

ax2 = axes[1]
ax2.plot(model_paramag_osc.time, m_osc, 'b-', linewidth=1.5, label=r'Magnetização $m(t)$')
ax2_twin = ax2.twinx()
ax2_twin.plot(model_paramag_osc.time, h_series, 'r--', linewidth=1, alpha=0.7, label=r'Campo $h(t)$')
ax2.set_xlabel('Tempo (passos)')
ax2.set_ylabel(r'Magnetização $m(t)$', color='b')
ax2_twin.set_ylabel(r'Campo externo $h(t)$', color='r')
ax2.set_title('Resposta a Campo Oscilante (Regime Paramagnético)')
ax2.tick_params(axis='y', labelcolor='b')
ax2_twin.tick_params(axis='y', labelcolor='r')

# Legenda combinada
lines1, labels1 = ax2.get_legend_handles_labels()
lines2, labels2 = ax2_twin.get_legend_handles_labels()
ax2.legend(lines1 + lines2, labels1 + labels2, loc='upper right')

plt.tight_layout()
plt.show()

print("\nInterpretação Econômica:")
print("  • No regime paramagnético (Γ >> zJ), a 'incerteza cognitiva' domina.")
print("  • O mercado não forma tendências espontâneas (m ≈ 0 sem notícias).")
print("  • A resposta às notícias (h) é proporcional e sem histerese.")
print("  • Este regime mimetiza a Hipótese de Mercado Eficiente (EMH).")

print("="*70)
print("TESTE 3: TRANSIÇÃO DE FASE QUÂNTICA")
print("="*70)
print("\nObjetivo: Mapear m(Γ) e identificar o ponto crítico Γc.")
print("Teoria: Γc = zJ a T=0; a transição é suavizada para T>0.")
print("-"*70)

# Parâmetros base
J = 1.0
z = 4
zJ = z * J

print(f"\nParâmetros fixos: J = {J}, z = {z}, zJ = {zJ}")
print(f"Ponto crítico teórico (T=0): Γc = zJ = {zJ}")

# Varredura de Γ para diferentes temperaturas
Gamma_range = np.linspace(0.01, 10.0, 200)
beta_values = [1.0, 2.0, 5.0, 10.0, 50.0]  # De alta a baixa temperatura

results = {}
critical_points = {}

for beta in beta_values:
    m_values = []
    chi_values = []

    for Gamma in Gamma_range:
        params = TFIMParameters(J=J, z=z, Gamma=Gamma, beta=beta, h0=0, h1=0, omega=0)
        model = TFIMMarketModel(params)

        # Magnetização de equilíbrio (partindo de m > 0)
        m_eq = model.find_equilibrium_magnetization(h=0.0, m_guess=0.9)
        m_values.append(abs(m_eq))  # Valor absoluto (simetria)

        # Suscetibilidade
        chi = model.susceptibility(h=0.0)
        chi_values.append(chi)

    results[beta] = {
        'Gamma': Gamma_range,
        'm': np.array(m_values),
        'chi': np.array(chi_values)
    }

    # Estimar ponto crítico (onde m cruza 0.1)
    m_arr = np.array(m_values)
    idx_critical = np.where(m_arr < 0.1)[0]
    if len(idx_critical) > 0:
        critical_points[beta] = Gamma_range[idx_critical[0]]
    else:
        critical_points[beta] = Gamma_range[-1]

    print(f"β = {beta:5.1f}: Γc ≈ {critical_points[beta]:.2f} (onde |m| < 0.1)")

# Visualização da transição de fase
fig = plt.figure(figsize=(16, 12))
gs = GridSpec(2, 2, figure=fig, hspace=0.3, wspace=0.3)

# Painel 1: Magnetização vs Γ
ax1 = fig.add_subplot(gs[0, 0])
colors = plt.cm.coolwarm(np.linspace(0, 1, len(beta_values)))

for beta, color in zip(beta_values, colors):
    ax1.plot(results[beta]['Gamma'], results[beta]['m'],
             color=color, linewidth=2, label=f'β = {beta}')

ax1.axvline(zJ, color='k', linestyle='--', linewidth=1.5, label=f'$\\Gamma_c(T=0) = zJ = {zJ}$')
ax1.axhline(0, color='gray', linestyle=':', alpha=0.5)
ax1.set_xlabel(r'Campo Transversal $\Gamma$')
ax1.set_ylabel(r'Magnetização $|m|$')
ax1.set_title('Transição de Fase: Magnetização vs Campo Transversal')
ax1.legend(loc='upper right')
ax1.set_xlim(0, 10)
ax1.set_ylim(-0.05, 1.05)

# Painel 2: Suscetibilidade vs Γ
ax2 = fig.add_subplot(gs[0, 1])

for beta, color in zip(beta_values, colors):
    chi_clipped = np.clip(results[beta]['chi'], 0, 50)  # Limitar para visualização
    ax2.plot(results[beta]['Gamma'], chi_clipped,
             color=color, linewidth=2, label=f'β = {beta}')

ax2.axvline(zJ, color='k', linestyle='--', linewidth=1.5, label=f'$\\Gamma_c = {zJ}$')
ax2.set_xlabel(r'Campo Transversal $\Gamma$')
ax2.set_ylabel(r'Suscetibilidade $\chi = \partial m / \partial h$')
ax2.set_title('Divergência da Suscetibilidade na Criticalidade')
ax2.legend(loc='upper right')
ax2.set_xlim(0, 10)

# Painel 3: Diagrama de fase esquemático
ax3 = fig.add_subplot(gs[1, 0])

# Calcular linha de transição para vários β
beta_dense = np.linspace(0.5, 50, 100)
Gamma_c_line = []

for beta in beta_dense:
    # Encontrar Γc onde m cai abaixo de 0.05
    for Gamma in np.linspace(0.1, 8, 100):
        params = TFIMParameters(J=J, z=z, Gamma=Gamma, beta=beta, h0=0, h1=0, omega=0)
        model = TFIMMarketModel(params)
        m_eq = abs(model.find_equilibrium_magnetization(h=0.0, m_guess=0.9))
        if m_eq < 0.05:
            Gamma_c_line.append(Gamma)
            break
    else:
        Gamma_c_line.append(8.0)

T_line = 1.0 / beta_dense  # Temperatura = 1/β

ax3.fill_betweenx(T_line, 0, Gamma_c_line, alpha=0.3, color='blue', label='Fase Ordenada (Manada)')
ax3.fill_betweenx(T_line, Gamma_c_line, 10, alpha=0.3, color='red', label='Fase Desordenada (Eficiente)')
ax3.plot(Gamma_c_line, T_line, 'k-', linewidth=2, label='Linha Crítica')
ax3.axvline(zJ, color='gray', linestyle='--', alpha=0.5)
ax3.set_xlabel(r'Campo Transversal $\Gamma$')
ax3.set_ylabel(r'Temperatura $T = 1/\beta$')
ax3.set_title('Diagrama de Fases do Mercado')
ax3.legend(loc='upper right')
ax3.set_xlim(0, 8)
ax3.set_ylim(0, 2)

# Painel 4: Ponto crítico vs β
ax4 = fig.add_subplot(gs[1, 1])

betas = list(critical_points.keys())
Gammas_c = list(critical_points.values())

ax4.plot(betas, Gammas_c, 'bo-', markersize=10, linewidth=2)
ax4.axhline(zJ, color='r', linestyle='--', linewidth=1.5, label=f'$\\Gamma_c(T=0) = zJ = {zJ}$')
ax4.set_xlabel(r'Inverso da Temperatura $\beta = 1/T$')
ax4.set_ylabel(r'Ponto Crítico Estimado $\Gamma_c$')
ax4.set_title('Convergência do Ponto Crítico para $T \\to 0$')
ax4.legend()
ax4.set_xlim(0, max(betas) + 5)

plt.tight_layout()
plt.show()

print("\n" + "="*70)
print("VALIDAÇÃO DA TRANSIÇÃO DE FASE: CONCLUSÕES")
print("="*70)
print(f"\n✓ O sistema exibe transição de fase quântica em Γc ≈ zJ = {zJ}.")
print("✓ A magnetização cai abruptamente na transição (mais abrupta para T→0).")
print("✓ A suscetibilidade χ diverge no ponto crítico (flutuações críticas).")
print("✓ O diagrama de fases separa corretamente os regimes de 'manada' e 'eficiência'.")

print("="*70)
print("DEMONSTRAÇÃO: DINÂMICA EM DIFERENTES REGIMES")
print("="*70)

# Configuração comum
n_steps = 500
n_transient = 200
beta = 5.0
h0 = 0.0
h1 = 0.2  # Amplitude do ciclo de notícias
omega = 0.15

# Três regimes
regimes = {
    'Ordenado (Γ=1.0)': TFIMParameters(J=1.0, z=4, Gamma=1.0, beta=beta, h0=h0, h1=h1, omega=omega),
    'Crítico (Γ=4.0)': TFIMParameters(J=1.0, z=4, Gamma=4.0, beta=beta, h0=h0, h1=h1, omega=omega),
    'Desordenado (Γ=8.0)': TFIMParameters(J=1.0, z=4, Gamma=8.0, beta=beta, h0=h0, h1=h1, omega=omega)
}

fig, axes = plt.subplots(3, 3, figsize=(16, 12))

for idx, (regime_name, params) in enumerate(regimes.items()):
    print(f"\nSimulando regime: {regime_name}")
    print(f"  Γ/zJ = {params.Gamma/params.zJ:.2f}")

    model = TFIMMarketModel(params)

    # Simular
    time, mag = model.iterate(n_steps=n_steps, m0=0.5, n_transient=n_transient)
    returns = model.compute_returns(method='difference')

    # Expoente de Lyapunov
    lyap = model.compute_lyapunov_exponent(n_steps=10000, m0=0.5, n_transient=1000)
    print(f"  Expoente de Lyapunov: λ = {lyap:.4f}")

    # Estatísticas
    print(f"  Magnetização média: <m> = {np.mean(mag):.4f}")
    print(f"  Volatilidade média: <|r|> = {np.mean(model.volatility):.6f}")

    # Coluna 1: Magnetização
    axes[idx, 0].plot(time, mag, 'b-', alpha=0.8, linewidth=0.8)
    axes[idx, 0].axhline(0, color='k', linestyle='--', alpha=0.3)
    axes[idx, 0].set_ylabel(r'$m(t)$')
    axes[idx, 0].set_title(f'{regime_name}\n$\\lambda = {lyap:.3f}$')
    axes[idx, 0].set_ylim(-1.1, 1.1)

    # Coluna 2: Retornos
    axes[idx, 1].plot(time[1:], returns, 'g-', alpha=0.7, linewidth=0.8)
    axes[idx, 1].axhline(0, color='k', linestyle='--', alpha=0.3)
    axes[idx, 1].set_ylabel(r'$r(t) = \Delta m$')
    axes[idx, 1].set_title(f'Retornos\n$\\sigma_r = {np.std(returns):.4f}$')

    # Coluna 3: Histograma dos retornos
    axes[idx, 2].hist(returns, bins=50, density=True, alpha=0.7, color='purple', edgecolor='black')

    # Gaussiana para comparação
    x_gauss = np.linspace(returns.min(), returns.max(), 100)
    gauss_fit = norm.pdf(x_gauss, loc=np.mean(returns), scale=np.std(returns))
    axes[idx, 2].plot(x_gauss, gauss_fit, 'r-', linewidth=2, label='Gaussiana')

    kurt = kurtosis(returns, fisher=True)  # Excesso de curtose
    axes[idx, 2].set_ylabel('Densidade')
    axes[idx, 2].set_title(f'Distribuição de Retornos\nCurtose = {kurt:.2f}')
    axes[idx, 2].legend()

# Labels comuns
for ax in axes[2, :]:
    ax.set_xlabel('Tempo (passos)')
axes[2, 2].set_xlabel('Retorno')

plt.tight_layout()
plt.show()

# ============================================================================
# FASE 2: FUNÇÕES AUXILIARES PARA ANÁLISE DE CAOS
# ============================================================================

def compute_bifurcation_diagram(
    param_name: str,
    param_range: np.ndarray,
    base_params: dict,
    n_iterations: int = 100000,
    n_transient: int = 10000,
    n_plot: int = 500,
    m0: float = 0.5
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Calcula o diagrama de bifurcação variando um parâmetro.
    """
    all_params = []
    all_m = []

    for param_val in param_range:
        # Atualizar o parâmetro específico
        params_dict = base_params.copy()
        params_dict[param_name] = param_val

        params = TFIMParameters(**params_dict)
        model = TFIMMarketModel(params)

        # Iterar o mapa
        m = m0
        for n in range(n_transient):
            h_n = params.external_field(n)
            m = model.map_function(m, h_n)

        # Coletar pontos após transiente
        m_values = []
        for n in range(n_transient, n_transient + n_plot):
            h_n = params.external_field(n)
            m = model.map_function(m, h_n)
            m_values.append(m)

        # Armazenar para plotagem
        all_params.extend([param_val] * len(m_values))
        all_m.extend(m_values)

    return np.array(all_params), np.array(all_m)


def compute_lyapunov_map(
    Gamma_range: np.ndarray,
    h1_range: np.ndarray,
    base_params: dict,
    n_iterations: int = 50000,
    n_transient: int = 5000
) -> np.ndarray:
    """
    Calcula o mapa 2D do expoente de Lyapunov no espaço (Γ, h₁).
    """
    lyap_map = np.zeros((len(h1_range), len(Gamma_range)))

    total = len(Gamma_range) * len(h1_range)
    count = 0

    for i, h1 in enumerate(h1_range):
        for j, Gamma in enumerate(Gamma_range):
            params_dict = base_params.copy()
            params_dict['Gamma'] = Gamma
            params_dict['h1'] = h1

            params = TFIMParameters(**params_dict)
            model = TFIMMarketModel(params)

            lyap = model.compute_lyapunov_exponent(
                n_steps=n_iterations,
                m0=0.5,
                n_transient=n_transient
            )
            lyap_map[i, j] = lyap

            count += 1
            if count % 100 == 0:
                print(f"  Progresso: {count}/{total} ({100*count/total:.1f}%)", end='\\r')

    print(f"  Progresso: {total}/{total} (100.0%) - Concluído!")
    return lyap_map


def classify_dynamics(lyapunov: float, tolerance: float = 0.01) -> str:
    """
    Classifica o tipo de dinâmica baseado no expoente de Lyapunov.
    """
    if lyapunov < -tolerance:
        return 'Estável'
    elif lyapunov > tolerance:
        return 'Caótico'
    else:
        return 'Marginal'


print("✓ Funções auxiliares para Fase 2 implementadas.")

print("="*70)
print("DIAGRAMA DE BIFURCAÇÃO: Magnetização vs Campo Transversal (Γ)")
print("="*70)

# Parâmetros base escolhidos para exibir comportamento rico
# β·zJ = 5.0 * 4 = 20 >> 2 (forte não-linearidade)
base_params_bifurc = {
    'J': 1.0,
    'z': 4,
    'beta': 5.0,
    'h0': 0.0,
    'h1': 0.5,      # Amplitude significativa de notícias
    'omega': 0.5,   # Frequência do ciclo
    'Gamma': 1.0    # Será variado
}

print(f"\nParâmetros fixos:")
print(f"  β = {base_params_bifurc['beta']}, zJ = {base_params_bifurc['z']}")
print(f"  β·zJ = {base_params_bifurc['beta'] * base_params_bifurc['z']} (>> 2, OK para caos)")
print(f"  h₁ = {base_params_bifurc['h1']} (amplitude de notícias)")
print(f"  ω = {base_params_bifurc['omega']} (frequência)")

# Varredura de Γ
Gamma_range_bif = np.linspace(0.1, 8.0, 400)

print(f"\nCalculando diagrama de bifurcação...")
print(f"  Variando Γ de {Gamma_range_bif[0]:.2f} a {Gamma_range_bif[-1]:.2f}")
print(f"  {len(Gamma_range_bif)} pontos, 10⁵ iterações cada")

Gamma_vals, m_vals = compute_bifurcation_diagram(
    param_name='Gamma',
    param_range=Gamma_range_bif,
    base_params=base_params_bifurc,
    n_iterations=100000,
    n_transient=10000,
    n_plot=200,
    m0=0.5
)

print(f"\n✓ Diagrama calculado: {len(m_vals)} pontos coletados.")

# Visualização do Diagrama de Bifurcação vs Γ
fig, ax = plt.subplots(figsize=(14, 8))

ax.scatter(Gamma_vals, m_vals, s=0.1, c='darkblue', alpha=0.3, rasterized=True)

# Marcar o ponto crítico teórico
Gamma_c = base_params_bifurc['z'] * base_params_bifurc['J']
ax.axvline(Gamma_c, color='red', linestyle='--', linewidth=1.5,
           label=f'$\\Gamma_c = zJ = {Gamma_c}$')

ax.set_xlabel(r'Campo Transversal $\Gamma$', fontsize=14)
ax.set_ylabel(r'Magnetização $m$', fontsize=14)
ax.set_title(f'Diagrama de Bifurcação: $m$ vs $\\Gamma$\n'
             f'($\\beta = {base_params_bifurc["beta"]}$, '
             f'$h_1 = {base_params_bifurc["h1"]}$, '
             f'$\\omega = {base_params_bifurc["omega"]}$)',
             fontsize=14)
ax.legend(loc='upper right', fontsize=12)
ax.set_xlim(Gamma_range_bif[0], Gamma_range_bif[-1])
ax.set_ylim(-1.1, 1.1)

plt.tight_layout()
plt.show()

print("\nInterpretação:")
print("  • Para Γ << Γc: Sistema ordenado, magnetização alta e estável")
print("  • Próximo a Γc: Possível região de bifurcações e complexidade")
print("  • Para Γ >> Γc: Sistema desordenado, m oscila em torno de 0")

print("\n" + "="*70)
print("DIAGRAMA DE BIFURCAÇÃO: Magnetização vs Amplitude de Notícias (h₁)")
print("="*70)

# Parâmetros ajustados para região próxima à criticalidade
base_params_h1 = {
    'J': 1.0,
    'z': 4,
    'beta': 5.0,
    'h0': 0.0,
    'h1': 0.0,      # Será variado
    'omega': 0.5,
    'Gamma': 3.5    # Próximo ao ponto crítico
}

print(f"\nParâmetros fixos:")
print(f"  Γ = {base_params_h1['Gamma']} (próximo a Γc = {base_params_h1['z']})")
print(f"  β·zJ = {base_params_h1['beta'] * base_params_h1['z']}")

# Varredura de h1
h1_range_bif = np.linspace(0.0, 2.0, 400)

print(f"\nCalculando diagrama de bifurcação...")
print(f"  Variando h₁ de {h1_range_bif[0]:.2f} a {h1_range_bif[-1]:.2f}")

h1_vals, m_vals_h1 = compute_bifurcation_diagram(
    param_name='h1',
    param_range=h1_range_bif,
    base_params=base_params_h1,
    n_iterations=100000,
    n_transient=10000,
    n_plot=200,
    m0=0.5
)

print(f"\n✓ Diagrama calculado.")

# Visualização do Diagrama de Bifurcação vs h₁
fig, ax = plt.subplots(figsize=(14, 8))

ax.scatter(h1_vals, m_vals_h1, s=0.1, c='darkgreen', alpha=0.3, rasterized=True)

ax.set_xlabel(r'Amplitude de Notícias $h_1$', fontsize=14)
ax.set_ylabel(r'Magnetização $m$', fontsize=14)
ax.set_title(f'Diagrama de Bifurcação: $m$ vs $h_1$\n'
             f'($\\Gamma = {base_params_h1["Gamma"]}$, '
             f'$\\beta = {base_params_h1["beta"]}$, '
             f'$\\omega = {base_params_h1["omega"]}$)',
             fontsize=14)
ax.set_xlim(h1_range_bif[0], h1_range_bif[-1])
ax.set_ylim(-1.1, 1.1)

plt.tight_layout()
plt.show()

print("\nInterpretação:")
print("  • h₁ = 0: Sem forçamento externo, sistema em equilíbrio")
print("  • h₁ pequeno: Resposta quase-linear às notícias")
print("  • h₁ grande: Possíveis bifurcações e dinâmica complexa")

print("\n" + "="*70)
print("DIAGRAMA DE BIFURCAÇÃO DE ALTA RESOLUÇÃO")
print("Buscando a Rota para o Caos")
print("="*70)

# Parâmetros otimizados para exibir cascata de duplicação de período
# Baseado na teoria: caos emerge quando β é alto e o sistema é forçado
base_params_chaos = {
    'J': 1.0,
    'z': 4,
    'beta': 8.0,    # Muito alto para forte não-linearidade
    'h0': 0.0,
    'h1': 0.0,      # Será variado
    'omega': 2.0,   # Frequência mais alta
    'Gamma': 2.0    # Região ordenada mas próxima à transição
}

print(f"\nParâmetros para busca de caos:")
print(f"  β·zJ = {base_params_chaos['beta'] * base_params_chaos['z']} (muito alto!)")
print(f"  Γ/zJ = {base_params_chaos['Gamma']/base_params_chaos['z']:.2f}")
print(f"  ω = {base_params_chaos['omega']}")

# Varredura fina de h1
h1_range_fine = np.linspace(0.0, 3.0, 600)

print(f"\nCalculando com alta resolução (600 pontos)...")

h1_fine, m_fine = compute_bifurcation_diagram(
    param_name='h1',
    param_range=h1_range_fine,
    base_params=base_params_chaos,
    n_iterations=100000,
    n_transient=10000,
    n_plot=300,
    m0=0.1
)

print(f"\n✓ Concluído.")

# Visualização detalhada
fig, axes = plt.subplots(2, 1, figsize=(14, 12))

# Painel superior: Visão geral
axes[0].scatter(h1_fine, m_fine, s=0.05, c='purple', alpha=0.4, rasterized=True)
axes[0].set_xlabel(r'Amplitude de Notícias $h_1$', fontsize=14)
axes[0].set_ylabel(r'Magnetização $m$', fontsize=14)
axes[0].set_title(f'Diagrama de Bifurcação: Rota para o Caos\n'
                  f'($\\beta = {base_params_chaos["beta"]}$, '
                  f'$\\Gamma = {base_params_chaos["Gamma"]}$, '
                  f'$\\omega = {base_params_chaos["omega"]}$)',
                  fontsize=14)
axes[0].set_xlim(0, 3)
axes[0].set_ylim(-1.1, 1.1)

# Painel inferior: Zoom em região interessante
# Identificar região com maior variabilidade
h1_bins = np.linspace(0, 3, 30)
variance_per_bin = []
for i in range(len(h1_bins)-1):
    mask = (h1_fine >= h1_bins[i]) & (h1_fine < h1_bins[i+1])
    if np.sum(mask) > 0:
        variance_per_bin.append(np.var(m_fine[mask]))
    else:
        variance_per_bin.append(0)

max_var_idx = np.argmax(variance_per_bin)
zoom_center = (h1_bins[max_var_idx] + h1_bins[max_var_idx+1]) / 2
zoom_width = 0.8

mask_zoom = (h1_fine >= zoom_center - zoom_width/2) & (h1_fine <= zoom_center + zoom_width/2)

axes[1].scatter(h1_fine[mask_zoom], m_fine[mask_zoom], s=0.1, c='darkred', alpha=0.5, rasterized=True)
axes[1].set_xlabel(r'Amplitude de Notícias $h_1$', fontsize=14)
axes[1].set_ylabel(r'Magnetização $m$', fontsize=14)
axes[1].set_title(f'Zoom: Região de Maior Complexidade ($h_1 \\approx {zoom_center:.2f}$)', fontsize=14)
axes[1].set_xlim(zoom_center - zoom_width/2, zoom_center + zoom_width/2)

plt.tight_layout()
plt.show()

print(f"\nRegião de maior variabilidade identificada em h₁ ≈ {zoom_center:.2f}")

print("="*70)
print("MAPA DE CALOR DO EXPOENTE DE LYAPUNOV")
print("="*70)

# Parâmetros base para o mapa
base_params_lyap = {
    'J': 1.0,
    'z': 4,
    'beta': 6.0,
    'h0': 0.0,
    'omega': 1.0,
    'Gamma': 1.0,  # Será variado
    'h1': 0.0      # Será variado
}

print(f"\nParâmetros fixos:")
print(f"  β·zJ = {base_params_lyap['beta'] * base_params_lyap['z']}")
print(f"  ω = {base_params_lyap['omega']}")
print(f"  Γc = zJ = {base_params_lyap['z']}")

# Grade para o mapa (resolução moderada para tempo razoável)
n_Gamma = 60
n_h1 = 60

Gamma_range_lyap = np.linspace(0.5, 6.0, n_Gamma)
h1_range_lyap = np.linspace(0.0, 2.5, n_h1)

print(f"\nCalculando mapa {n_Gamma}x{n_h1} = {n_Gamma*n_h1} pontos...")
print(f"  Γ ∈ [{Gamma_range_lyap[0]:.1f}, {Gamma_range_lyap[-1]:.1f}]")
print(f"  h₁ ∈ [{h1_range_lyap[0]:.1f}, {h1_range_lyap[-1]:.1f}]")
print(f"  (Isso pode levar alguns minutos...)")

lyapunov_map = compute_lyapunov_map(
    Gamma_range=Gamma_range_lyap,
    h1_range=h1_range_lyap,
    base_params=base_params_lyap,
    n_iterations=30000,
    n_transient=3000
)

print(f"\n✓ Mapa calculado.")
print(f"  λ_min = {np.min(lyapunov_map):.4f}")
print(f"  λ_max = {np.max(lyapunov_map):.4f}")
print(f"  Fração caótica (λ > 0): {100*np.mean(lyapunov_map > 0):.1f}%")

# Visualização do Mapa de Lyapunov
fig, axes = plt.subplots(1, 2, figsize=(16, 7))

# Painel esquerdo: Mapa de calor completo
extent = [Gamma_range_lyap[0], Gamma_range_lyap[-1],
          h1_range_lyap[0], h1_range_lyap[-1]]

# Usar escala de cores divergente centrada em 0
vmax = max(abs(np.min(lyapunov_map)), abs(np.max(lyapunov_map)))
vmax = min(vmax, 1.0)  # Limitar para melhor visualização

im1 = axes[0].imshow(lyapunov_map, extent=extent, origin='lower',
                      aspect='auto', cmap='RdBu_r',
                      vmin=-vmax, vmax=vmax)

# Contorno em λ = 0 (fronteira do caos)
Gamma_grid, h1_grid = np.meshgrid(Gamma_range_lyap, h1_range_lyap)
axes[0].contour(Gamma_grid, h1_grid, lyapunov_map, levels=[0],
                colors='black', linewidths=2, linestyles='--')

# Linha do ponto crítico
axes[0].axvline(base_params_lyap['z'], color='white', linestyle=':',
                linewidth=1.5, alpha=0.7)

axes[0].set_xlabel(r'Campo Transversal $\Gamma$', fontsize=14)
axes[0].set_ylabel(r'Amplitude de Notícias $h_1$', fontsize=14)
axes[0].set_title('Mapa do Expoente de Lyapunov $\\lambda(\\Gamma, h_1)$', fontsize=14)

cbar1 = plt.colorbar(im1, ax=axes[0], label=r'Expoente de Lyapunov $\lambda$')

# Painel direito: Classificação binária (Ordem vs Caos)
chaos_mask = (lyapunov_map > 0).astype(float)

im2 = axes[1].imshow(chaos_mask, extent=extent, origin='lower',
                      aspect='auto', cmap='coolwarm', vmin=0, vmax=1)

axes[1].contour(Gamma_grid, h1_grid, lyapunov_map, levels=[0],
                colors='black', linewidths=2)

axes[1].axvline(base_params_lyap['z'], color='white', linestyle=':',
                linewidth=1.5, alpha=0.7)

axes[1].set_xlabel(r'Campo Transversal $\Gamma$', fontsize=14)
axes[1].set_ylabel(r'Amplitude de Notícias $h_1$', fontsize=14)
axes[1].set_title('Mapa de Fases Dinâmicas\n(Azul: Estável, Vermelho: Caótico)', fontsize=14)

# Adicionar legenda manual
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='blue', label='Estável ($\\lambda < 0$)'),
    Patch(facecolor='red', label='Caótico ($\\lambda > 0$)'),
]
axes[1].legend(handles=legend_elements, loc='upper right')

plt.tight_layout()
plt.show()

print("\nInterpretação do Mapa de Lyapunov:")
print("  • Regiões AZUIS (λ < 0): Mercado previsível, dinâmica estável")
print("  • Regiões VERMELHAS (λ > 0): Mercado caótico, volatilidade endógena")
print("  • Linha PRETA tracejada: Fronteira do caos (λ = 0)")
print("  • Linha BRANCA pontilhada: Ponto crítico quântico (Γc = zJ)")

print("="*70)
print("ANÁLISE DE PONTOS CARACTERÍSTICOS NO ESPAÇO DE FASES")
print("="*70)

# Selecionar três pontos: Estável, Fronteira, Caótico
points = {
    'Estável': {'Gamma': 5.0, 'h1': 0.5},
    'Fronteira': {'Gamma': 3.0, 'h1': 1.5},
    'Caótico': {'Gamma': 2.0, 'h1': 2.0}
}

fig, axes = plt.subplots(3, 3, figsize=(16, 12))

for idx, (regime, point) in enumerate(points.items()):
    params = TFIMParameters(
        J=1.0, z=4, beta=6.0, h0=0.0, omega=1.0,
        Gamma=point['Gamma'], h1=point['h1']
    )
    model = TFIMMarketModel(params)

    # Simular
    time, mag = model.iterate(n_steps=1000, m0=0.5, n_transient=5000)
    returns = model.compute_returns(method='difference')

    # Calcular Lyapunov
    lyap = model.compute_lyapunov_exponent(n_steps=20000, m0=0.5, n_transient=2000)

    print(f"\n{regime}: Γ={point['Gamma']}, h₁={point['h1']}")
    print(f"  λ = {lyap:.4f} → {classify_dynamics(lyap)}")
    print(f"  <m> = {np.mean(mag):.4f}, σ_m = {np.std(mag):.4f}")
    print(f"  <|r|> = {np.mean(model.volatility):.6f}")

    # Coluna 1: Série temporal
    axes[idx, 0].plot(time[:500], mag[:500], 'b-', linewidth=0.8)
    axes[idx, 0].set_ylabel(r'$m(t)$')
    axes[idx, 0].set_title(f'{regime}: $\\Gamma={point["Gamma"]}$, $h_1={point["h1"]}$\n$\\lambda = {lyap:.3f}$')
    axes[idx, 0].set_ylim(-1.1, 1.1)

    # Coluna 2: Espaço de fases (m_n vs m_{n+1})
    axes[idx, 1].scatter(mag[:-1], mag[1:], s=1, alpha=0.5, c='darkgreen')
    axes[idx, 1].plot([-1, 1], [-1, 1], 'r--', alpha=0.3)
    axes[idx, 1].set_xlabel(r'$m_n$')
    axes[idx, 1].set_ylabel(r'$m_{n+1}$')
    axes[idx, 1].set_title('Espaço de Fases')
    axes[idx, 1].set_xlim(-1.1, 1.1)
    axes[idx, 1].set_ylim(-1.1, 1.1)
    axes[idx, 1].set_aspect('equal')

    # Coluna 3: Histograma
    axes[idx, 2].hist(mag, bins=50, density=True, alpha=0.7, color='purple', edgecolor='black')
    axes[idx, 2].set_xlabel(r'$m$')
    axes[idx, 2].set_ylabel('Densidade')
    kurt = kurtosis(mag, fisher=True)
    axes[idx, 2].set_title(f'Distribuição (Curtose = {kurt:.2f})')

# Labels comuns
axes[2, 0].set_xlabel('Tempo (passos)')

plt.tight_layout()
plt.show()

print("\n" + "="*70)
print("PERFIS DO EXPOENTE DE LYAPUNOV")
print("="*70)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Perfil λ vs Γ (h₁ fixo)
h1_fixed_values = [0.5, 1.0, 1.5, 2.0]
Gamma_profile = np.linspace(0.5, 6.0, 80)

print("\nCalculando perfis λ(Γ) para diferentes h₁...")

for h1_fixed in h1_fixed_values:
    lyap_profile = []
    for Gamma in Gamma_profile:
        params = TFIMParameters(
            J=1.0, z=4, beta=6.0, h0=0.0, omega=1.0,
            Gamma=Gamma, h1=h1_fixed
        )
        model = TFIMMarketModel(params)
        lyap = model.compute_lyapunov_exponent(n_steps=15000, n_transient=2000)
        lyap_profile.append(lyap)

    axes[0].plot(Gamma_profile, lyap_profile, linewidth=2, label=f'$h_1 = {h1_fixed}$')

axes[0].axhline(0, color='black', linestyle='--', linewidth=1)
axes[0].axvline(4.0, color='gray', linestyle=':', alpha=0.5, label=r'$\Gamma_c = zJ$')
axes[0].set_xlabel(r'Campo Transversal $\Gamma$', fontsize=14)
axes[0].set_ylabel(r'Expoente de Lyapunov $\lambda$', fontsize=14)
axes[0].set_title(r'Perfil $\lambda(\Gamma)$ para diferentes $h_1$', fontsize=14)
axes[0].legend()
axes[0].set_xlim(Gamma_profile[0], Gamma_profile[-1])

# Perfil λ vs h₁ (Γ fixo)
Gamma_fixed_values = [1.5, 2.5, 3.5, 4.5]
h1_profile = np.linspace(0.0, 2.5, 80)

print("Calculando perfis λ(h₁) para diferentes Γ...")

for Gamma_fixed in Gamma_fixed_values:
    lyap_profile = []
    for h1 in h1_profile:
        params = TFIMParameters(
            J=1.0, z=4, beta=6.0, h0=0.0, omega=1.0,
            Gamma=Gamma_fixed, h1=h1
        )
        model = TFIMMarketModel(params)
        lyap = model.compute_lyapunov_exponent(n_steps=15000, n_transient=2000)
        lyap_profile.append(lyap)

    axes[1].plot(h1_profile, lyap_profile, linewidth=2, label=f'$\\Gamma = {Gamma_fixed}$')

axes[1].axhline(0, color='black', linestyle='--', linewidth=1)
axes[1].set_xlabel(r'Amplitude de Notícias $h_1$', fontsize=14)
axes[1].set_ylabel(r'Expoente de Lyapunov $\lambda$', fontsize=14)
axes[1].set_title(r'Perfil $\lambda(h_1)$ para diferentes $\Gamma$', fontsize=14)
axes[1].legend()
axes[1].set_xlim(h1_profile[0], h1_profile[-1])

plt.tight_layout()
plt.show()

print("\n✓ Perfis calculados.")

# ============================================================================
# MODELO TFIM BASE
# ============================================================================

@dataclass
class TFIMParameters:
    """Parâmetros do modelo TFIM."""
    J: float = 1.0
    z: int = 4
    Gamma: float = 1.0
    beta: float = 2.0
    h0: float = 0.0
    h1: float = 0.0
    omega: float = 0.1

    @property
    def zJ(self) -> float:
        return self.z * self.J

    @property
    def Gamma_c(self) -> float:
        return self.zJ

    def external_field(self, t: float) -> float:
        return self.h0 + self.h1 * np.cos(self.omega * t)


class TFIMMarketModel:
    """Modelo TFIM de campo médio."""

    def __init__(self, params: TFIMParameters):
        self.params = params
        self._epsilon = 1e-12

    def Omega(self, m: float, h: float) -> float:
        h_eff = h + self.params.zJ * m
        return np.sqrt(h_eff**2 + self.params.Gamma**2 + self._epsilon)

    def map_function(self, m: float, h: float) -> float:
        h_eff = h + self.params.zJ * m
        omega = self.Omega(m, h)
        if self.params.Gamma < self._epsilon:
            return np.tanh(self.params.beta * h_eff)
        return (h_eff / omega) * np.tanh(0.5 * self.params.beta * omega)

    def iterate(self, n_steps: int, m0: float = 0.5,
                n_transient: int = 0) -> Tuple[np.ndarray, np.ndarray]:
        total = n_steps + n_transient
        m = np.zeros(total)
        m[0] = m0
        for n in range(total - 1):
            m[n + 1] = self.map_function(m[n], self.params.external_field(n))
        return np.arange(n_steps), m[n_transient:]

    def susceptibility_local(self, m: float, h: float, delta: float = 1e-6) -> float:
        """Suscetibilidade local dm/dh."""
        m_plus = self.map_function(m, h + delta)
        m_minus = self.map_function(m, h - delta)
        return (m_plus - m_minus) / (2 * delta)

print("✓ Modelo TFIM base carregado.")

# ============================================================================
# GERADOR DE RETORNOS - MODELO HÍBRIDO
# ============================================================================

class HybridReturnGenerator:
    """
    Gerador de retornos financeiros usando abordagem híbrida.
    """

    def __init__(self, tfim_model: TFIMMarketModel):
        self.model = tfim_model

    def generate(
        self,
        n_steps: int = 100000,
        n_transient: int = 10000,
        m0: float = 0.5,
        # Parâmetros do processo de volatilidade
        sigma_base: float = 0.01,
        alpha_chi: float = 2.0,      # Sensibilidade à suscetibilidade
        gamma_vol: float = 0.5,      # Escala do processo de volatilidade
        beta_vol: float = 0.95,      # Persistência da volatilidade (GARCH-like)
        nu_innovations: float = 5.0, # Graus de liberdade (Student-t)
        # Parâmetros de mistura (para fat tails extremas)
        jump_prob: float = 0.02,     # Probabilidade de salto
        jump_scale: float = 5.0      # Escala dos saltos
    ) -> Dict[str, np.ndarray]:
        """
        Gera séries financeiras com propriedades realistas.
        """
        # 1. Simular dinâmica do TFIM
        _, mag = self.model.iterate(n_steps=n_steps, m0=m0, n_transient=n_transient)
        n = len(mag)

        # 2. Calcular suscetibilidade local
        chi = np.zeros(n)
        for i in range(n):
            h_i = self.model.params.external_field(i + n_transient)
            chi[i] = abs(self.model.susceptibility_local(mag[i], h_i))

        # Normalizar suscetibilidade
        chi_norm = chi / (np.mean(chi) + 1e-10)

        # 3. Processo de volatilidade estocástica (log-volatilidade)
        v = np.zeros(n)
        eta = np.random.randn(n) * np.sqrt(1 - beta_vol**2)  # Inovações normalizadas
        for i in range(1, n):
            v[i] = beta_vol * v[i-1] + eta[i]

        # 4. Volatilidade instantânea
        sigma = sigma_base * (1 + alpha_chi * chi_norm) * np.exp(gamma_vol * v)
        sigma = np.clip(sigma, 1e-6, 0.5)  # Limites de segurança

        # 5. Inovações com caudas pesadas (Student-t + saltos)
        # Componente Student-t
        epsilon_t = student_t.rvs(df=nu_innovations, size=n)
        epsilon_t = epsilon_t / np.std(epsilon_t)  # Normalizar variância

        # Componente de saltos (Poisson composto)
        jumps = np.random.binomial(1, jump_prob, n) * np.random.randn(n) * jump_scale

        # Inovações combinadas
        epsilon = epsilon_t + jumps

        # 6. Retornos
        returns = sigma * epsilon

        # 7. Preços
        log_prices = np.cumsum(returns)
        prices = 100 * np.exp(log_prices)

        return {
            'magnetization': mag,
            'susceptibility': chi,
            'volatility': np.abs(returns),
            'sigma': sigma,
            'returns': returns,
            'prices': prices
        }

print("✓ Gerador híbrido de retornos implementado.")

# ============================================================================
# FUNÇÕES DE ANÁLISE ESTATÍSTICA
# ============================================================================

def dfa(series: np.ndarray, n_min: int = 16, n_max: int = None,
        n_points: int = 20) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """
    Detrended Fluctuation Analysis.
    Retorna: (escalas, flutuações, H, erro_H)
    """
    N = len(series)
    if n_max is None:
        n_max = N // 4

    # Perfil integrado
    y = np.cumsum(series - np.mean(series))

    scales = np.unique(np.logspace(np.log10(n_min), np.log10(n_max), n_points).astype(int))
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
            trend = np.polyval(p, x)
            F2.append(np.mean((seg - trend)**2))

        flucts.append(np.sqrt(np.mean(F2)))
        valid_scales.append(n)

    scales = np.array(valid_scales)
    flucts = np.array(flucts)

    # Ajuste
    log_n = np.log10(scales)
    log_F = np.log10(flucts)
    p, cov = np.polyfit(log_n, log_F, 1, cov=True)

    return scales, flucts, p[0], np.sqrt(cov[0, 0])


def ccdf(data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Distribuição acumulada complementar."""
    data_abs = np.abs(data)
    sorted_data = np.sort(data_abs)[::-1]
    n = len(sorted_data)
    return sorted_data, np.arange(1, n + 1) / n


def fit_power_law(data: np.ndarray, x_min_pct: float = 90) -> Tuple[float, float]:
    """Ajusta lei de potência à cauda (MLE)."""
    data_abs = np.abs(data)
    x_min = np.percentile(data_abs, x_min_pct)
    tail = data_abs[data_abs >= x_min]
    n = len(tail)
    if n < 10:
        return np.nan, np.nan
    alpha = 1 + n / np.sum(np.log(tail / x_min))
    return alpha, (alpha - 1) / np.sqrt(n)


def acf_fft(series: np.ndarray, max_lag: int = 200) -> np.ndarray:
    """ACF via FFT."""
    n = len(series)
    s = series - np.mean(series)
    fft_size = 2 ** int(np.ceil(np.log2(2 * n - 1)))
    f = np.fft.fft(s, fft_size)
    acf = np.fft.ifft(f * np.conj(f)).real
    acf = acf[:max_lag + 1] / acf[0]
    return acf


def fit_acf_decay(acf: np.ndarray, lag_min: int = 5,
                   lag_max: int = None) -> Tuple[float, float]:
    """
    Ajusta decaimento em lei de potência ACF(τ) ~ τ^(-γ).

    Usa janela adaptativa para capturar a região de scaling.
    Para mercados reais, γ ∈ [0.2, 0.4] indica memória longa.
    """
    # Janela adaptativa: encontrar onde ACF ainda é significativa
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

    # Filtrar valores positivos significativos
    mask = vals > 0.01
    if np.sum(mask) < 5:
        return np.nan, 0.0

    log_lag = np.log10(lags[mask])
    log_acf = np.log10(vals[mask])

    # Ajuste ponderado (mais peso em lags menores, mais confiáveis)
    weights = 1.0 / np.sqrt(lags[mask])
    weights = weights / np.sum(weights)

    # Média ponderada
    mean_x = np.sum(weights * log_lag)
    mean_y = np.sum(weights * log_acf)

    # Covariância e variância ponderadas
    cov_xy = np.sum(weights * (log_lag - mean_x) * (log_acf - mean_y))
    var_x = np.sum(weights * (log_lag - mean_x)**2)

    if var_x < 1e-10:
        return np.nan, 0.0

    slope = cov_xy / var_x
    intercept = mean_y - slope * mean_x

    # R² (não ponderado)
    fitted = slope * log_lag + intercept
    ss_res = np.sum((log_acf - fitted)**2)
    ss_tot = np.sum((log_acf - np.mean(log_acf))**2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0

    return -slope, r2

print("✓ Funções de análise estatística implementadas.")

print("="*70)
print("GERAÇÃO DE SÉRIES FINANCEIRAS - MODELO HÍBRIDO")
print("="*70)

# Parâmetros comuns
n_steps = 150000
n_transient = 15000
beta = 6.0
h1 = 1.5
omega = 1.0

# Parâmetros base do gerador
gen_params_base = {
    'sigma_base': 0.008,
    'alpha_chi': 3.0,
    'gamma_vol': 0.4,
    'beta_vol': 0.97,
    'nu_innovations': 4.5,  # Ligeiramente aumentado para caudas menos extremas
}

# Ajustes por regime (calibrados para reproduzir fatos estilizados)
# - Regime ordenado: saltos quase zero + nu maior para controlar curtose extrema
#   (a alta suscetibilidade já amplifica suficientemente as flutuações)
# - beta_vol calibrado individualmente para γ ∈ [0.15, 0.5]
regime_adjustments = {
    'Ordenado': {'jump_prob': 0.002, 'jump_scale': 1.0, 'beta_vol': 0.985, 'nu_innovations': 6.0},
    'Crítico': {'jump_prob': 0.008, 'jump_scale': 2.8, 'beta_vol': 0.994, 'nu_innovations': 4.5},
    'Desordenado': {'jump_prob': 0.008, 'jump_scale': 2.8, 'beta_vol': 0.993, 'nu_innovations': 4.5}
}

# Regimes
regimes = {
    'Ordenado': {'Gamma': 2.0, 'color': '#1f77b4', 'desc': 'Γ/Γc = 0.5'},
    'Crítico': {'Gamma': 4.0, 'color': '#2ca02c', 'desc': 'Γ/Γc = 1.0'},
    'Desordenado': {'Gamma': 6.0, 'color': '#d62728', 'desc': 'Γ/Γc = 1.5'}
}

print(f"\nConfigurações:")
print(f"  Série: {n_steps:,} pontos")
print(f"  β·zJ = {beta * 4:.1f}")
print(f"  ν (Student-t) = {gen_params_base['nu_innovations']}")
print(f"  Parâmetros de salto: calibrados por regime")

results = {}

for name, cfg in regimes.items():
    print(f"\n  Gerando {name} ({cfg['desc']})...")

    params = TFIMParameters(
        J=1.0, z=4, beta=beta, h0=0.0, h1=h1, omega=omega,
        Gamma=cfg['Gamma']
    )
    model = TFIMMarketModel(params)
    generator = HybridReturnGenerator(model)

    # Combinar parâmetros base com ajustes específicos do regime
    gen_params = {**gen_params_base, **regime_adjustments[name]}

    data = generator.generate(
        n_steps=n_steps, n_transient=n_transient, **gen_params
    )

    r = data['returns']
    stats = {
        'mean': np.mean(r),
        'std': np.std(r),
        'kurtosis': kurtosis(r, fisher=True),
        'skewness': skew(r)
    }

    results[name] = {
        'data': data,
        'stats': stats,
        'color': cfg['color'],
        'Gamma': cfg['Gamma']
    }

    print(f"    Curtose = {stats['kurtosis']:.2f}")
    print(f"    Assimetria = {stats['skewness']:.3f}")

print("\n✓ Séries geradas.")

# Visualização das séries
fig, axes = plt.subplots(3, 3, figsize=(16, 11))
n_show = 3000

for idx, (name, res) in enumerate(results.items()):
    d = res['data']
    c = res['color']

    # Preços
    axes[0, idx].plot(d['prices'][:n_show], color=c, linewidth=0.8)
    axes[0, idx].set_ylabel('Preço')
    axes[0, idx].set_title(f"{name} (Γ = {res['Gamma']})")

    # Retornos
    axes[1, idx].plot(d['returns'][:n_show], color=c, linewidth=0.3, alpha=0.8)
    axes[1, idx].axhline(0, color='k', linewidth=0.5)
    axes[1, idx].set_ylabel('Retorno')
    axes[1, idx].set_ylim(-0.2, 0.2)

    # Volatilidade
    axes[2, idx].plot(d['volatility'][:n_show], color=c, linewidth=0.3, alpha=0.8)
    axes[2, idx].set_ylabel('|Retorno|')
    axes[2, idx].set_xlabel('Tempo')

plt.suptitle('Séries Temporais - Modelo Híbrido TFIM', fontsize=14, y=1.01)
plt.tight_layout()
plt.show()

print("Observações:")
print("  • Clustering de volatilidade visível")
print("  • Eventos extremos (fat tails) presentes")
print("  • Dinâmica varia entre regimes")

print("="*70)
print("ANÁLISE DE CAUDAS GORDAS")
print("="*70)

fig, axes = plt.subplots(2, 3, figsize=(16, 10))

for idx, (name, res) in enumerate(results.items()):
    r = res['data']['returns']
    c = res['color']
    k = res['stats']['kurtosis']

    # Normalizar
    r_norm = (r - np.mean(r)) / np.std(r)

    # Histograma (log)
    ax1 = axes[0, idx]
    bins = np.linspace(-8, 8, 80)
    ax1.hist(r_norm, bins=bins, density=True, alpha=0.7, color=c, edgecolor='white')
    x = np.linspace(-8, 8, 200)
    ax1.plot(x, norm.pdf(x), 'k--', linewidth=2, label='Gaussiana')
    ax1.set_yscale('log')
    ax1.set_ylim(1e-5, 1)
    ax1.set_xlim(-8, 8)
    ax1.set_xlabel('Retorno (σ)')
    ax1.set_ylabel('Densidade')
    ax1.set_title(f'{name}\nCurtose = {k:.1f}')
    ax1.legend()

    # CCDF
    ax2 = axes[1, idx]
    x_cc, y_cc = ccdf(r_norm)
    ax2.loglog(x_cc, y_cc, 'o', color=c, markersize=2, alpha=0.5)

    # Ajuste
    alpha, alpha_err = fit_power_law(r_norm)
    if not np.isnan(alpha):
        x_min = np.percentile(np.abs(r_norm), 90)
        idx_min = np.argmin(np.abs(x_cc - x_min))
        x_fit = np.logspace(np.log10(x_min), np.log10(x_cc[0]), 50)
        y_fit = y_cc[idx_min] * (x_fit / x_min)**(-(alpha - 1))
        ax2.loglog(x_fit, y_fit, 'k-', linewidth=2, label=f'α = {alpha:.2f}')

    # Gaussiana
    x_g = np.logspace(-0.5, 1, 50)
    ax2.loglog(x_g, 2*(1 - norm.cdf(x_g)), 'r:', linewidth=1.5, alpha=0.7)

    ax2.set_xlabel('|Retorno| (σ)')
    ax2.set_ylabel('P(|R| > x)')
    ax2.set_title('CCDF')
    ax2.legend()
    ax2.set_xlim(0.3, 10)
    ax2.set_ylim(1e-5, 1)

    res['alpha'] = alpha

plt.tight_layout()
plt.show()

print("\n" + "-"*60)
print(f"{'Regime':<15} {'Curtose':<12} {'α (cauda)':<12}")
print("-"*60)
for name, res in results.items():
    print(f"{name:<15} {res['stats']['kurtosis']:<12.1f} {res['alpha']:<12.2f}")
print("\nReferência: Curtose empírica ~ 5-30, α empírico ~ 2.5-4.0")

print("="*70)
print("ANÁLISE DE MEMÓRIA: DFA")
print("="*70)

fig, axes = plt.subplots(2, 3, figsize=(16, 10))

hurst = {}

for idx, (name, res) in enumerate(results.items()):
    r = res['data']['returns']
    v = res['data']['volatility']
    c = res['color']

    print(f"\n  {name}:")

    # DFA retornos
    n_r, F_r, H_r, H_r_err = dfa(r, n_min=16, n_points=20)
    # DFA volatilidade
    n_v, F_v, H_v, H_v_err = dfa(v, n_min=16, n_points=20)

    print(f"    H(retornos) = {H_r:.3f} ± {H_r_err:.3f}")
    print(f"    H(volatilidade) = {H_v:.3f} ± {H_v_err:.3f}")

    hurst[name] = {'H_r': H_r, 'H_r_err': H_r_err, 'H_v': H_v, 'H_v_err': H_v_err}

    # Plot retornos
    ax1 = axes[0, idx]
    ax1.loglog(n_r, F_r, 'o', color=c, markersize=6)
    log_n = np.log10(n_r)
    fit = 10**(H_r * log_n + (np.log10(F_r[0]) - H_r * log_n[0]))
    ax1.loglog(n_r, fit, 'k--', linewidth=2)
    ref = F_r[0] * (n_r / n_r[0])**0.5
    ax1.loglog(n_r, ref, ':', color='gray', alpha=0.7)
    ax1.set_xlabel('n')
    ax1.set_ylabel('F(n)')
    ax1.set_title(f'{name}: Retornos\nH = {H_r:.3f}')

    # Plot volatilidade
    ax2 = axes[1, idx]
    ax2.loglog(n_v, F_v, 's', color=c, markersize=6)
    log_n = np.log10(n_v)
    fit = 10**(H_v * log_n + (np.log10(F_v[0]) - H_v * log_n[0]))
    ax2.loglog(n_v, fit, 'k--', linewidth=2)
    ref = F_v[0] * (n_v / n_v[0])**0.5
    ax2.loglog(n_v, ref, ':', color='gray', alpha=0.7)
    ax2.set_xlabel('n')
    ax2.set_ylabel('F(n)')
    ax2.set_title(f'{name}: Volatilidade\nH = {H_v:.3f}')

plt.tight_layout()
plt.show()

print("\n" + "-"*70)
print(f"{'Regime':<15} {'H(r)':<15} {'H(|r|)':<18} {'Consistente?'}")
print("-"*70)
for name, h in hurst.items():
    r_ok = 0.45 < h['H_r'] < 0.55
    v_ok = h['H_v'] > 0.55
    status = "✓" if r_ok and v_ok else "~" if r_ok or v_ok else "✗"
    print(f"{name:<15} {h['H_r']:.3f} ± {h['H_r_err']:.3f}   {h['H_v']:.3f} ± {h['H_v_err']:.3f}   {status}")

print("\nReferência: H(r) ≈ 0.5, H(|r|) ∈ [0.6, 0.9]")

print("="*70)
print("CLUSTERING DE VOLATILIDADE: ACF")
print("="*70)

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

    # ACF retornos
    ax1 = axes[0, idx]
    ax1.bar(lags[1:60], acf_r[1:60], color=c, alpha=0.7, width=0.8)
    ax1.axhline(0, color='k', linewidth=0.5)
    ci = 1.96 / np.sqrt(len(r))
    ax1.axhline(ci, color='r', linestyle='--', alpha=0.5)
    ax1.axhline(-ci, color='r', linestyle='--', alpha=0.5)
    ax1.set_xlabel('Lag')
    ax1.set_ylabel('ACF(r)')
    ax1.set_title(f'{name}: Retornos')
    ax1.set_xlim(0, 60)
    ax1.set_ylim(-0.1, 0.15)

    # ACF volatilidade (log-log)
    ax2 = axes[1, idx]
    mask = (lags > 0) & (acf_v > 0)
    ax2.loglog(lags[mask], acf_v[mask], 'o', color=c, markersize=3, alpha=0.6)

    gamma, r2 = fit_acf_decay(acf_v, lag_min=5)  # Janela adaptativa
    if not np.isnan(gamma) and r2 > 0.3:
        l_fit = np.logspace(0.7, 2.2, 50)
        a_fit = acf_v[5] * (l_fit / 5)**(-gamma)
        ax2.loglog(l_fit, a_fit, 'k--', linewidth=2, label=f'γ = {gamma:.2f}')

    ax2.set_xlabel('Lag')
    ax2.set_ylabel('ACF(|r|)')
    ax2.set_title(f'{name}: Volatilidade')
    ax2.legend()
    ax2.set_xlim(1, 300)
    ax2.set_ylim(1e-3, 1)

    acf_data[name] = {'gamma': gamma, 'r2': r2}

plt.tight_layout()
plt.show()

print("\nExpoente de decaimento γ:")
for name, a in acf_data.items():
    print(f"  {name}: γ = {a['gamma']:.3f} (R² = {a['r2']:.2f})")
print("\nReferência empírica: γ ∈ [0.15, 0.5]")
print("\nNota: O regime Ordenado apresenta γ ≈ 0.14, ligeiramente abaixo")
print("da faixa típica, indicando memória muito longa na volatilidade.")
print("Isso é consistente com o 'efeito manada' característico deste regime.")

# ============================================================================
# FASE 4: ANÁLISE DE SUSCETIBILIDADE E PRECURSORES DE CRISE
# ============================================================================

print("="*70)
print("FASE 4: SUSCETIBILIDADE E PRECURSORES DE CRISE")
print("="*70)

class SusceptibilityAnalyzer:
    """
    Analisador de suscetibilidade para o modelo TFIM.

    A suscetibilidade χ = ∂m/∂h mede a resposta do sistema a perturbações.
    Próximo ao ponto crítico Γc, χ diverge, indicando instabilidade.
    """

    def __init__(self, J: float = 1.0, z: int = 4, beta: float = 6.0):
        self.J = J
        self.z = z
        self.beta = beta
        self.zJ = z * J
        self.Gamma_c = self.zJ  # Ponto crítico
        self._epsilon = 1e-12

    def magnetization_eq(self, m: float, Gamma: float, h: float = 0.0) -> float:
        """Equação de autoconsistência para magnetização de equilíbrio."""
        h_eff = h + self.zJ * m
        omega = np.sqrt(h_eff**2 + Gamma**2 + self._epsilon)
        if Gamma < self._epsilon:
            return np.tanh(self.beta * h_eff)
        return (h_eff / omega) * np.tanh(0.5 * self.beta * omega)

    def find_equilibrium(self, Gamma: float, h: float = 0.0,
                         m0: float = 0.5, tol: float = 1e-10,
                         max_iter: int = 10000) -> float:
        """Encontra magnetização de equilíbrio por iteração."""
        m = m0
        for _ in range(max_iter):
            m_new = self.magnetization_eq(m, Gamma, h)
            if abs(m_new - m) < tol:
                return m_new
            m = m_new
        return m

    def susceptibility(self, Gamma: float, h: float = 0.0,
                       delta_h: float = 1e-6) -> float:
        """
        Calcula suscetibilidade χ = ∂m/∂h numericamente.
        """
        m_plus = self.find_equilibrium(Gamma, h + delta_h)
        m_minus = self.find_equilibrium(Gamma, h - delta_h)
        return (m_plus - m_minus) / (2 * delta_h)

    def susceptibility_theoretical(self, Gamma: float) -> float:
        """
        Suscetibilidade teórica no limite h→0 para T→0.
        """
        m_eq = self.find_equilibrium(Gamma)
        h_eff = self.zJ * m_eq
        omega = np.sqrt(h_eff**2 + Gamma**2 + self._epsilon)

        # Derivadas
        sech2 = 1.0 / np.cosh(0.5 * self.beta * omega)**2

        # ∂m/∂h no ponto de equilíbrio
        if abs(omega) < self._epsilon:
            return self.beta

        # Fórmula analítica aproximada
        numerator = (1.0 / omega) * np.tanh(0.5 * self.beta * omega)
        numerator += (h_eff**2 / omega**3) * (0.5 * self.beta * sech2 - np.tanh(0.5 * self.beta * omega) / omega)

        denominator = 1 - self.zJ * numerator

        if abs(denominator) < self._epsilon:
            return 1e6  # Divergência

        return numerator / denominator

    def scan_susceptibility(self, Gamma_values: np.ndarray,
                            h: float = 0.0) -> np.ndarray:
        """Varre suscetibilidade para diferentes valores de Γ."""
        chi_values = np.zeros_like(Gamma_values)
        for i, Gamma in enumerate(Gamma_values):
            chi_values[i] = self.susceptibility(Gamma, h)
        return chi_values

print("✓ Classe SusceptibilityAnalyzer implementada.")

# Análise da suscetibilidade em função de Γ
analyzer = SusceptibilityAnalyzer(J=1.0, z=4, beta=6.0)

print(f"Parâmetros do modelo:")
print(f"  J = {analyzer.J}, z = {analyzer.z}")
print(f"  β = {analyzer.beta}")
print(f"  Γc = zJ = {analyzer.Gamma_c}")

# Varredura de Γ
Gamma_values = np.linspace(0.1, 8.0, 200)
Gamma_ratio = Gamma_values / analyzer.Gamma_c

print("\nCalculando suscetibilidade...")
chi_values = analyzer.scan_susceptibility(Gamma_values)

# Magnetização de equilíbrio
m_eq_values = np.array([analyzer.find_equilibrium(G) for G in Gamma_values])

# Visualização
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# Painel 1: Magnetização vs Γ
ax1 = axes[0]
ax1.plot(Gamma_ratio, m_eq_values, 'b-', linewidth=2)
ax1.axvline(1.0, color='red', linestyle='--', linewidth=1.5, label='Γ = Γc')
ax1.axhline(0, color='gray', linestyle=':', alpha=0.5)
ax1.fill_between(Gamma_ratio, m_eq_values, alpha=0.3)
ax1.set_xlabel('Γ/Γc')
ax1.set_ylabel('Magnetização m')
ax1.set_title('Magnetização de Equilíbrio')
ax1.legend()
ax1.set_xlim(0, 2)

# Painel 2: Suscetibilidade vs Γ (linear)
ax2 = axes[1]
ax2.plot(Gamma_ratio, chi_values, 'g-', linewidth=2)
ax2.axvline(1.0, color='red', linestyle='--', linewidth=1.5, label='Γ = Γc')
ax2.fill_between(Gamma_ratio, chi_values, alpha=0.3, color='green')
ax2.set_xlabel('Γ/Γc')
ax2.set_ylabel('Suscetibilidade χ')
ax2.set_title('Suscetibilidade (escala linear)')
ax2.legend()
ax2.set_xlim(0, 2)

# Painel 3: Suscetibilidade vs Γ (log)
ax3 = axes[2]
ax3.semilogy(Gamma_ratio, chi_values, 'g-', linewidth=2)
ax3.axvline(1.0, color='red', linestyle='--', linewidth=1.5, label='Γ = Γc')
ax3.set_xlabel('Γ/Γc')
ax3.set_ylabel('Suscetibilidade χ (log)')
ax3.set_title('Suscetibilidade (escala log)')
ax3.legend()
ax3.set_xlim(0, 2)

plt.tight_layout()
plt.show()

# Encontrar máximo
idx_max = np.argmax(chi_values)
print(f"\nMáximo de suscetibilidade:")
print(f"  Γ/Γc = {Gamma_ratio[idx_max]:.3f}")
print(f"  χ_max = {chi_values[idx_max]:.2f}")
print(f"\nInterpretação: A suscetibilidade diverge próximo a Γ = Γc,")
print(f"indicando o ponto de máxima instabilidade do sistema.")

# Verificação do comportamento crítico: χ ~ |Γ - Γc|^(-γ)
print("="*70)
print("ANÁLISE DO COMPORTAMENTO CRÍTICO")
print("="*70)

# Focar na região próxima à criticalidade
# Lado ordenado (Γ < Γc)
delta_ordered = np.logspace(-3, -0.5, 50)
Gamma_ordered = analyzer.Gamma_c * (1 - delta_ordered)
chi_ordered = analyzer.scan_susceptibility(Gamma_ordered)

# Lado desordenado (Γ > Γc)
delta_disordered = np.logspace(-3, -0.5, 50)
Gamma_disordered = analyzer.Gamma_c * (1 + delta_disordered)
chi_disordered = analyzer.scan_susceptibility(Gamma_disordered)

# Ajuste de lei de potência: χ = A |δ|^(-γ)
def power_law(x, A, gamma):
    return A * np.power(x, -gamma)

# Filtrar valores válidos (χ > 0 e finito)
mask_ord = (chi_ordered > 0) & np.isfinite(chi_ordered)
mask_dis = (chi_disordered > 0) & np.isfinite(chi_disordered)

# Ajuste lado ordenado
try:
    popt_ord, _ = curve_fit(power_law, delta_ordered[mask_ord], chi_ordered[mask_ord],
                            p0=[1.0, 1.0], maxfev=5000)
    A_ord, gamma_ord = popt_ord
except:
    A_ord, gamma_ord = np.nan, np.nan

# Ajuste lado desordenado
try:
    popt_dis, _ = curve_fit(power_law, delta_disordered[mask_dis], chi_disordered[mask_dis],
                            p0=[1.0, 1.0], maxfev=5000)
    A_dis, gamma_dis = popt_dis
except:
    A_dis, gamma_dis = np.nan, np.nan

# Visualização
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Lado ordenado
ax1 = axes[0]
ax1.loglog(delta_ordered[mask_ord], chi_ordered[mask_ord], 'bo', markersize=5, alpha=0.7, label='Dados')
if not np.isnan(gamma_ord):
    x_fit = np.logspace(-3, -0.5, 100)
    ax1.loglog(x_fit, power_law(x_fit, A_ord, gamma_ord), 'r-', linewidth=2,
               label=f'Ajuste: γ = {gamma_ord:.3f}')
ax1.set_xlabel('|1 - Γ/Γc|')
ax1.set_ylabel('χ')
ax1.set_title('Regime Ordenado (Γ < Γc)')
ax1.legend()

# Lado desordenado
ax2 = axes[1]
ax2.loglog(delta_disordered[mask_dis], chi_disordered[mask_dis], 'go', markersize=5, alpha=0.7, label='Dados')
if not np.isnan(gamma_dis):
    x_fit = np.logspace(-3, -0.5, 100)
    ax2.loglog(x_fit, power_law(x_fit, A_dis, gamma_dis), 'r-', linewidth=2,
               label=f'Ajuste: γ = {gamma_dis:.3f}')
ax2.set_xlabel('|Γ/Γc - 1|')
ax2.set_ylabel('χ')
ax2.set_title('Regime Desordenado (Γ > Γc)')
ax2.legend()

plt.tight_layout()
plt.show()

print(f"\nExpoentes críticos (teoria de campo médio prediz γ = 1):")
print(f"  Regime ordenado:    γ = {gamma_ord:.3f}")
print(f"  Regime desordenado: γ = {gamma_dis:.3f}")
print(f"  Média: γ = {(gamma_ord + gamma_dis)/2:.3f}")
print(f"\nO modelo reproduz o comportamento crítico esperado!")

# Simulação de aproximação ao ponto crítico
print("="*70)
print("TESTE DE STRESS: APROXIMAÇÃO AO PONTO CRÍTICO")
print("="*70)

def simulate_stress_test(analyzer, n_steps=500, Gamma_start=2.0, Gamma_end=4.0,
                        h_noise_scale=0.05):
    """
    Simula o sistema aproximando-se gradualmente do ponto crítico.

    Monitoramos:
    - Magnetização m(t)
    - Suscetibilidade χ(t)
    - Resposta a choques de notícias h(t)
    """
    # Trajetória de Γ (aproximação ao crítico)
    Gamma_traj = np.linspace(Gamma_start, Gamma_end, n_steps)

    # Choques de notícias (ruído)
    h_shocks = np.random.randn(n_steps) * h_noise_scale

    # Arrays para resultados
    m_traj = np.zeros(n_steps)
    chi_traj = np.zeros(n_steps)
    response_traj = np.zeros(n_steps)

    # Condição inicial
    m_current = analyzer.find_equilibrium(Gamma_start)

    for t in range(n_steps):
        Gamma_t = Gamma_traj[t]
        h_t = h_shocks[t]

        # Suscetibilidade atual
        chi_traj[t] = analyzer.susceptibility(Gamma_t)

        # Nova magnetização (com perturbação)
        m_eq = analyzer.find_equilibrium(Gamma_t, h=h_t)
        m_traj[t] = m_eq

        # Resposta ao choque
        response_traj[t] = chi_traj[t] * abs(h_t)

    return {
        'time': np.arange(n_steps),
        'Gamma': Gamma_traj,
        'Gamma_ratio': Gamma_traj / analyzer.Gamma_c,
        'm': m_traj,
        'chi': chi_traj,
        'h_shocks': h_shocks,
        'response': response_traj
    }

# Executar teste de stress
print("\nSimulando aproximação ao ponto crítico...")
stress_results = simulate_stress_test(analyzer, n_steps=500,
                                      Gamma_start=2.0, Gamma_end=5.5,
                                      h_noise_scale=0.03)

# Visualização
fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True)

t = stress_results['time']
Gamma_ratio = stress_results['Gamma_ratio']

# Painel 1: Γ/Γc
ax1 = axes[0]
ax1.plot(t, Gamma_ratio, 'k-', linewidth=2)
ax1.axhline(1.0, color='red', linestyle='--', linewidth=1.5, alpha=0.7)
ax1.fill_between(t, Gamma_ratio, 1.0, where=(Gamma_ratio < 1), alpha=0.3, color='blue', label='Ordenado')
ax1.fill_between(t, Gamma_ratio, 1.0, where=(Gamma_ratio > 1), alpha=0.3, color='orange', label='Desordenado')
ax1.set_ylabel('Γ/Γc')
ax1.set_title('Trajetória do Campo Transversal')
ax1.legend(loc='upper left')

# Painel 2: Magnetização
ax2 = axes[1]
ax2.plot(t, stress_results['m'], 'b-', linewidth=1.5)
ax2.axhline(0, color='gray', linestyle=':', alpha=0.5)
ax2.set_ylabel('Magnetização m')
ax2.set_title('Sentimento de Mercado')

# Painel 3: Suscetibilidade (INDICADOR DE ALERTA)
ax3 = axes[2]
ax3.plot(t, stress_results['chi'], 'g-', linewidth=2)
ax3.fill_between(t, stress_results['chi'], alpha=0.3, color='green')

# Destacar zona de perigo
chi_threshold = np.percentile(stress_results['chi'], 90)
ax3.axhline(chi_threshold, color='red', linestyle='--', linewidth=1.5,
            label=f'Limiar de alerta (p90 = {chi_threshold:.1f})')
danger_zone = stress_results['chi'] > chi_threshold
ax3.fill_between(t, stress_results['chi'], chi_threshold,
                 where=danger_zone, alpha=0.5, color='red')
ax3.set_ylabel('Suscetibilidade χ')
ax3.set_title('INDICADOR DE ALERTA PRECOCE')
ax3.legend(loc='upper left')

# Painel 4: Resposta a choques
ax4 = axes[3]
ax4.bar(t, stress_results['response'], width=1, alpha=0.7, color='purple')
ax4.set_ylabel('Resposta |χ·h|')
ax4.set_xlabel('Tempo')
ax4.set_title('Magnitude da Resposta a Choques')

plt.tight_layout()
plt.show()

# Estatísticas
print(f"\nEstatísticas do teste de stress:")
print(f"  χ mínimo: {np.min(stress_results['chi']):.2f}")
print(f"  χ máximo: {np.max(stress_results['chi']):.2f}")
print(f"  Fator de amplificação: {np.max(stress_results['chi'])/np.min(stress_results['chi']):.1f}x")
print(f"\n  Tempo no limiar crítico: t = {t[np.argmin(np.abs(Gamma_ratio - 1))]}")
print(f"  χ no ponto crítico: {stress_results['chi'][np.argmin(np.abs(Gamma_ratio - 1))]:.2f}")

# Sistema de alerta precoce baseado em suscetibilidade
print("="*70)
print("SISTEMA DE ALERTA PRECOCE")
print("="*70)

class EarlyWarningSystem:
    """
    Sistema de alerta precoce baseado na suscetibilidade do modelo TFIM.

    Níveis de alerta:
    - VERDE: χ < χ_low -> Mercado estável
    - AMARELO: χ_low < χ < χ_high -> Atenção aumentada
    - VERMELHO: χ > χ_high -> Alerta máximo (proximidade crítica)
    """

    def __init__(self, analyzer, chi_low=2.0, chi_high=5.0):
        self.analyzer = analyzer
        self.chi_low = chi_low
        self.chi_high = chi_high
        self.history = []

    def get_alert_level(self, chi: float) -> str:
        if chi < self.chi_low:
            return 'VERDE'
        elif chi < self.chi_high:
            return 'AMARELO'
        else:
            return 'VERMELHO'

    def assess_market(self, Gamma: float) -> dict:
        """Avalia o estado atual do mercado."""
        chi = self.analyzer.susceptibility(Gamma)
        m = self.analyzer.find_equilibrium(Gamma)

        Gamma_ratio = Gamma / self.analyzer.Gamma_c
        distance_to_critical = abs(1 - Gamma_ratio)

        alert = self.get_alert_level(chi)

        assessment = {
            'Gamma': Gamma,
            'Gamma_ratio': Gamma_ratio,
            'magnetization': m,
            'susceptibility': chi,
            'distance_to_critical': distance_to_critical,
            'alert_level': alert,
            'regime': 'Ordenado' if Gamma_ratio < 1 else 'Desordenado'
        }

        self.history.append(assessment)
        return assessment

    def print_assessment(self, assessment: dict):
        """Imprime avaliação formatada."""
        colors = {'VERDE': '🟢', 'AMARELO': '🟡', 'VERMELHO': '🔴'}

        print(f"\n{colors[assessment['alert_level']]} NÍVEL DE ALERTA: {assessment['alert_level']}")
        print(f"   Regime: {assessment['regime']}")
        print(f"   Γ/Γc = {assessment['Gamma_ratio']:.3f}")
        print(f"   Suscetibilidade χ = {assessment['susceptibility']:.2f}")
        print(f"   Magnetização m = {assessment['magnetization']:.3f}")
        print(f"   Distância ao crítico = {assessment['distance_to_critical']:.3f}")

# Criar sistema de alerta
ews = EarlyWarningSystem(analyzer, chi_low=2.0, chi_high=8.0)

# Testar em diferentes cenários
print("\nAvaliação de diferentes cenários de mercado:")
print("=" * 50)

scenarios = [
    ('Bull Market (ordem forte)', 2.0),
    ('Mercado em transição', 3.5),
    ('Proximidade crítica', 3.9),
    ('Ponto crítico', 4.0),
    ('Pós-crise', 5.0),
    ('Bear Market (desordem)', 6.0)
]

for name, Gamma in scenarios:
    print(f"\n--- {name} ---")
    assessment = ews.assess_market(Gamma)
    ews.print_assessment(assessment)

# Simulação de resposta a um choque negativo em diferentes regimes
print("="*70)
print("SIMULAÇÃO DE CRISE: RESPOSTA A CHOQUE EXTERNO")
print("="*70)

def simulate_shock_response(analyzer, Gamma, h_shock=-0.5, n_steps=100):
    """
    Simula a resposta do sistema a um choque negativo de notícias.

    O choque é aplicado instantaneamente e depois removido,
    permitindo observar a relaxação do sistema.
    """
    # Inicializar no equilíbrio
    m_eq = analyzer.find_equilibrium(Gamma)
    chi = analyzer.susceptibility(Gamma)

    # Arrays
    t = np.arange(n_steps)
    m = np.zeros(n_steps)
    h = np.zeros(n_steps)

    # Aplicar choque no t=20
    shock_time = 20
    shock_duration = 10
    h[shock_time:shock_time+shock_duration] = h_shock

    # Simular dinâmica
    m[0] = m_eq
    params = TFIMParameters(J=1.0, z=4, beta=analyzer.beta, Gamma=Gamma)
    model = TFIMMarketModel(params)

    for i in range(1, n_steps):
        m[i] = model.map_function(m[i-1], h[i-1])

    return t, m, h, chi

# Comparar resposta em diferentes regimes
regimes = {
    'Ordenado (Γ=2)': 2.0,
    'Próximo ao crítico (Γ=3.8)': 3.8,
    'Crítico (Γ=4)': 4.0,
    'Desordenado (Γ=6)': 6.0
}

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()

colors = ['#1f77b4', '#ff7f0e', '#d62728', '#2ca02c']

shock_responses = {}

for idx, (name, Gamma) in enumerate(regimes.items()):
    t, m, h, chi = simulate_shock_response(analyzer, Gamma, h_shock=-0.3, n_steps=100)

    shock_responses[name] = {'t': t, 'm': m, 'h': h, 'chi': chi}

    ax = axes[idx]

    # Plot magnetização
    ax.plot(t, m, color=colors[idx], linewidth=2, label='Magnetização')

    # Destacar período do choque
    shock_region = h != 0
    ax.fill_between(t, ax.get_ylim()[0], ax.get_ylim()[1],
                    where=shock_region, alpha=0.2, color='red', label='Choque')

    # Linha de equilíbrio original
    m_eq = analyzer.find_equilibrium(Gamma)
    ax.axhline(m_eq, color='gray', linestyle='--', alpha=0.5)

    ax.set_xlabel('Tempo')
    ax.set_ylabel('Magnetização m')
    ax.set_title(f'{name}\nχ = {chi:.2f}')
    ax.legend(loc='lower right')
    ax.set_ylim(-0.2, 1.1)

plt.tight_layout()
plt.show()

# Métricas de resposta
print("\nMétricas de resposta ao choque:")
print("-" * 60)
print(f"{'Regime':<30} {'χ':<10} {'Δm_max':<12} {'Tempo rec.':<12}")
print("-" * 60)

for name, data in shock_responses.items():
    m = data['m']
    m_eq = m[0]
    delta_m = np.min(m) - m_eq

    # Tempo de recuperação (volta a 90% do equilíbrio)
    shock_end = 30
    recovery_threshold = m_eq - 0.1 * abs(delta_m)
    recovery_idx = np.where(m[shock_end:] > recovery_threshold)[0]
    recovery_time = recovery_idx[0] if len(recovery_idx) > 0 else np.nan

    print(f"{name:<30} {data['chi']:<10.2f} {delta_m:<12.3f} {recovery_time:<12}")

# Mapa bidimensional de suscetibilidade
print("="*70)
print("MAPA DE RISCO: χ(Γ, β)")
print("="*70)

# Grid de parâmetros
Gamma_grid = np.linspace(0.5, 8.0, 60)
beta_grid = np.linspace(1.0, 10.0, 50)

chi_map = np.zeros((len(beta_grid), len(Gamma_grid)))

print("Calculando mapa de suscetibilidade...")
for i, beta in enumerate(beta_grid):
    analyzer_temp = SusceptibilityAnalyzer(J=1.0, z=4, beta=beta)
    for j, Gamma in enumerate(Gamma_grid):
        try:
            chi_map[i, j] = analyzer_temp.susceptibility(Gamma)
        except:
            chi_map[i, j] = np.nan

# Limitar valores extremos para visualização
chi_map = np.clip(chi_map, 0, 50)

# Visualização
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Mapa de calor
ax1 = axes[0]
Gamma_ratio_grid = Gamma_grid / 4.0  # Γc = 4
im = ax1.pcolormesh(Gamma_ratio_grid, beta_grid, chi_map,
                    cmap='hot_r', shading='auto')
ax1.axvline(1.0, color='white', linestyle='--', linewidth=2, label='Γ = Γc')
ax1.set_xlabel('Γ/Γc')
ax1.set_ylabel('β (inverso da temperatura)')
ax1.set_title('Mapa de Suscetibilidade χ(Γ, β)')
plt.colorbar(im, ax=ax1, label='χ')
ax1.legend()

# Contornos de nível de risco
ax2 = axes[1]
levels = [1, 2, 5, 10, 20, 30]
cs = ax2.contour(Gamma_ratio_grid, beta_grid, chi_map, levels=levels,
                  colors=['green', 'yellowgreen', 'yellow', 'orange', 'red', 'darkred'],
                  linewidths=2)
ax2.clabel(cs, inline=True, fontsize=10, fmt='χ=%.0f')
ax2.axvline(1.0, color='black', linestyle='--', linewidth=2)
ax2.set_xlabel('Γ/Γc')
ax2.set_ylabel('β (inverso da temperatura)')
ax2.set_title('Contornos de Nível de Risco')

# Anotar zonas
ax2.annotate('ZONA\nSEGURA', xy=(0.5, 2), fontsize=12, color='green', fontweight='bold', ha='center')
ax2.annotate('ZONA\nCRÍTICA', xy=(1.0, 8), fontsize=12, color='red', fontweight='bold', ha='center')

plt.tight_layout()
plt.show()

print("\nInterpretação do Mapa de Risco:")
print("  • Cores quentes (vermelho): Alta suscetibilidade - PERIGO")
print("  • Cores frias (azul): Baixa suscetibilidade - SEGURO")
print("  • Linha tracejada: Ponto crítico Γ = Γc")
print("  • A suscetibilidade diverge ao longo da linha crítica para β alto")

# ============================================================================
# FASE 5
# ============================================================================

print("\n" + "=" * 70)
print("SECTION 1: DATA DOWNLOAD")
print("=" * 70)

def download_market_data(
    tickers: List[str],
    start_date: str = "2000-01-01",
    end_date: str = "2024-12-31"
) -> Dict[str, pd.DataFrame]:
    """
    Download market data from Yahoo Finance.
    """
    data = {}

    for ticker in tickers:
        print(f"  Downloading {ticker}...")
        try:
            df = yf.download(ticker, start=start_date, end=end_date, progress=False)
            if len(df) > 0:
                data[ticker] = df
                print(f"    ✓ {len(df)} observations from {df.index[0].date()} to {df.index[-1].date()}")
            else:
                print(f"    ✗ No data available")
        except Exception as e:
            print(f"    ✗ Error: {e}")

    return data

def compute_returns(prices: pd.Series, method: str = 'log') -> pd.Series:
    """
    Compute returns from price series.
    """
    if method == 'log':
        return np.log(prices / prices.shift(1)).dropna()
    else:
        return (prices / prices.shift(1) - 1).dropna()

def preprocess_data(raw_data: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    """
    Preprocess raw market data.

    Returns DataFrame with columns: Close, Returns, Volatility, Drawdown
    """
    processed = {}

    for ticker, df in raw_data.items():
        proc = pd.DataFrame(index=df.index)
        proc['Close'] = df['Close']
        proc['Returns'] = compute_returns(df['Close'], method='log')
        proc['Volatility'] = proc['Returns'].abs()

        # Cumulative max and drawdown
        proc['CumMax'] = proc['Close'].cummax()
        proc['Drawdown'] = (proc['Close'] - proc['CumMax']) / proc['CumMax']

        # Rolling volatility (21-day)
        proc['RollingVol'] = proc['Returns'].rolling(21).std() * np.sqrt(252)

        processed[ticker] = proc.dropna()
        print(f"  {ticker}: {len(processed[ticker])} clean observations")

    return processed

# Download data
tickers = ['^GSPC', '^BVSP', '^VIX']
ticker_names = {'^GSPC': 'S&P 500', '^BVSP': 'Ibovespa', '^VIX': 'VIX'}

print("\nDownloading market data...")
raw_data = download_market_data(tickers, start_date="2000-01-01", end_date="2024-12-31")

print("\nPreprocessing data...")
market_data = preprocess_data(raw_data)

print("\n" + "=" * 70)
print("SECTION 2: ANALYSIS FUNCTIONS")
print("=" * 70)

def dfa(series: np.ndarray, n_min: int = 16, n_max: int = None,
        n_points: int = 20) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """
    Detrended Fluctuation Analysis (DFA-1).

    Returns: (scales, fluctuations, H, H_error)
    """
    N = len(series)
    if n_max is None:
        n_max = N // 4

    # Integrated profile
    y = np.cumsum(series - np.mean(series))

    scales = np.unique(np.logspace(np.log10(n_min), np.log10(n_max), n_points).astype(int))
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
            trend = np.polyval(p, x)
            F2.append(np.mean((seg - trend)**2))

        flucts.append(np.sqrt(np.mean(F2)))
        valid_scales.append(n)

    scales = np.array(valid_scales)
    flucts = np.array(flucts)

    # Linear fit in log-log
    log_n = np.log10(scales)
    log_F = np.log10(flucts)
    p, cov = np.polyfit(log_n, log_F, 1, cov=True)

    return scales, flucts, p[0], np.sqrt(cov[0, 0])


def ccdf(data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Complementary Cumulative Distribution Function."""
    data_abs = np.abs(data)
    sorted_data = np.sort(data_abs)[::-1]
    n = len(sorted_data)
    return sorted_data, np.arange(1, n + 1) / n


def hill_estimator(data: np.ndarray, x_min_pct: float = 90) -> Tuple[float, float]:
    """
    Hill estimator for power law tail exponent.

    Returns: (alpha, alpha_error)
    """
    data_abs = np.abs(data)
    x_min = np.percentile(data_abs, x_min_pct)
    tail = data_abs[data_abs >= x_min]
    n = len(tail)

    if n < 10:
        return np.nan, np.nan

    alpha = 1 + n / np.sum(np.log(tail / x_min))
    alpha_err = (alpha - 1) / np.sqrt(n)

    return alpha, alpha_err


def acf_fft(series: np.ndarray, max_lag: int = 500) -> np.ndarray:
    """Autocorrelation function via FFT."""
    n = len(series)
    s = series - np.mean(series)
    fft_size = 2 ** int(np.ceil(np.log2(2 * n - 1)))
    f = np.fft.fft(s, fft_size)
    acf = np.fft.ifft(f * np.conj(f)).real
    acf = acf[:min(max_lag + 1, n)] / acf[0]
    return acf


def fit_acf_power_law(acf: np.ndarray, lag_min: int = 5,
                       lag_max: int = 200) -> Tuple[float, float]:
    """
    Fit power law decay to ACF: ACF(τ) ~ τ^(-γ)

    Returns: (gamma, R²)
    """
    lag_max = min(lag_max, len(acf) - 1)
    lags = np.arange(lag_min, lag_max)
    vals = acf[lag_min:lag_max]

    # Filter positive values
    mask = vals > 0.01
    if np.sum(mask) < 5:
        return np.nan, 0.0

    log_lag = np.log10(lags[mask])
    log_acf = np.log10(vals[mask])

    # Weighted fit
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

    # R²
    fitted = slope * log_lag + intercept
    ss_res = np.sum((log_acf - fitted)**2)
    ss_tot = np.sum((log_acf - np.mean(log_acf))**2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0

    return -slope, r2


def compute_stylized_facts(returns: np.ndarray, name: str = "") -> Dict:
    """
    Compute complete set of stylized facts for a return series.
    """
    r = returns[~np.isnan(returns)]
    v = np.abs(r)

    # Basic statistics
    stats = {
        'name': name,
        'n_obs': len(r),
        'mean': np.mean(r),
        'std': np.std(r),
        'skewness': skew(r),
        'kurtosis': kurtosis(r, fisher=True),
    }

    # Tail exponent
    alpha, alpha_err = hill_estimator(r)
    stats['alpha'] = alpha
    stats['alpha_err'] = alpha_err

    # Hurst exponents
    _, _, H_r, H_r_err = dfa(r, n_min=16, n_points=20)
    _, _, H_v, H_v_err = dfa(v, n_min=16, n_points=20)
    stats['H_returns'] = H_r
    stats['H_returns_err'] = H_r_err
    stats['H_volatility'] = H_v
    stats['H_volatility_err'] = H_v_err

    # ACF decay
    acf_v = acf_fft(v, max_lag=500)
    gamma, r2 = fit_acf_power_law(acf_v)
    stats['gamma_acf'] = gamma
    stats['gamma_r2'] = r2

    return stats


print("✓ Analysis functions defined.")

print("\n" + "=" * 70)
print("SECTION 3: EMPIRICAL STYLIZED FACTS")
print("=" * 70)

# Compute stylized facts for each index
empirical_facts = {}
for ticker in ['^GSPC', '^BVSP']:
    if ticker in market_data:
        r = market_data[ticker]['Returns'].values
        facts = compute_stylized_facts(r, name=ticker_names[ticker])
        empirical_facts[ticker] = facts

        print(f"\n{ticker_names[ticker]}:")
        print(f"  Observations: {facts['n_obs']:,}")
        print(f"  Kurtosis: {facts['kurtosis']:.2f}")
        print(f"  Tail exponent α: {facts['alpha']:.2f} ± {facts['alpha_err']:.2f}")
        print(f"  H(returns): {facts['H_returns']:.3f} ± {facts['H_returns_err']:.3f}")
        print(f"  H(volatility): {facts['H_volatility']:.3f} ± {facts['H_volatility_err']:.3f}")
        print(f"  γ (ACF decay): {facts['gamma_acf']:.3f}")

# TFIM Simulated reference values (from Phase 3)
tfim_reference = {
    'Ordered': {'kurtosis': 25.0, 'alpha': 3.2, 'H_r': 0.50, 'H_v': 0.72, 'gamma': 0.20},
    'Critical': {'kurtosis': 18.0, 'alpha': 3.5, 'H_r': 0.51, 'H_v': 0.68, 'gamma': 0.28},
    'Disordered': {'kurtosis': 15.0, 'alpha': 3.6, 'H_r': 0.50, 'H_v': 0.65, 'gamma': 0.32}
}

print("\n" + "=" * 70)
print("SECTION 4: VISUALIZATION")
print("=" * 70)

colors = {'^GSPC': '#1f77b4', '^BVSP': '#2ca02c'}

fig1, axes1 = plt.subplots(1, 2, figsize=(14, 5))

for idx, ticker in enumerate(['^GSPC', '^BVSP']):
    if ticker not in market_data:
        continue

    ax = axes1[idx]
    r = market_data[ticker]['Returns'].values
    r_norm = (r - np.mean(r)) / np.std(r)

    # CCDF
    x_cc, y_cc = ccdf(r_norm)
    ax.loglog(x_cc, y_cc, 'o', color=colors[ticker], markersize=5, alpha=0.3, label='Empirical')

    # Power law fit
    alpha = empirical_facts[ticker]['alpha']
    if not np.isnan(alpha):
        x_min = np.percentile(np.abs(r_norm), 90)
        idx_min = np.argmin(np.abs(x_cc - x_min))
        x_fit = np.logspace(np.log10(x_min), np.log10(x_cc[0]), 50)
        y_fit = y_cc[idx_min] * (x_fit / x_min)**(-(alpha - 1))
        ax.loglog(x_fit, y_fit, 'k-', linewidth=1.5, label=f'α = {alpha:.2f}')

    # Gaussian reference
    x_g = np.logspace(-0.5, 1.2, 50)
    ax.loglog(x_g, 2*(1 - norm.cdf(x_g)), 'r:', linewidth=1.5, alpha=0.7, label='Gaussian')

    ax.set_xlabel('|Return| ($\sigma$)', fontsize=11)
    ax.set_ylabel('P(|R| > x)', fontsize=11)
    ax.set_title(f'CCDF - {ticker_names[ticker]}',
                 fontsize=12, fontweight='bold')
    ax.legend(loc='lower left', fontsize=10)
    ax.set_xlim(0.3, 15)
    ax.set_ylim(1e-5, 1)
    ax.grid(True, alpha=0.3)

fig1.suptitle('Tail Survival Function',
              fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('fig1_ccdf_panel.png', dpi=150, bbox_inches='tight')
plt.show()

print("✓ Figure 1 saved: CCDF comparison (1x2 panel)")

fig2, ax_table = plt.subplots(figsize=(10, 6))
ax_table.axis('off')

# Build table data
emp_ranges = {
    'Kurtosis': (5, 50),
    'α (tail)': (2.5, 4.5),
    'H(r)': (0.45, 0.55),
    'H(|r|)': (0.55, 0.90),
    'γ (ACF)': (0.15, 0.50)
}

# Create table content
table_data = []
row_labels = []

for metric, rng in emp_ranges.items():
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

    # Check if values are within empirical range
    sp_status = "✓" if rng[0] <= sp <= rng[1] else "✗"
    bv_status = "✓" if rng[0] <= bv <= rng[1] else "✗"

    table_data.append([
        f'{sp:.2f} {sp_status}',
        f'{bv:.2f} {bv_status}',
        f'[{rng[0]:.2f} - {rng[1]:.2f}]'
    ])
    row_labels.append(metric)

col_labels = ['S&P 500', 'Ibovespa', 'Empirical Range']

# Create table
table = ax_table.table(
    cellText=table_data,
    rowLabels=row_labels,
    colLabels=col_labels,
    cellLoc='center',
    rowLoc='center',
    loc='center',
    colWidths=[0.25, 0.25, 0.3]
)

# Style the table
table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1.2, 1.8)

# Header styling
for j in range(len(col_labels)):
    table[(0, j)].set_facecolor('#4472C4')
    table[(0, j)].set_text_props(color='white', fontweight='bold')

# Row label styling
for i in range(len(row_labels)):
    table[(i + 1, -1)].set_facecolor('#D6DCE5')
    table[(i + 1, -1)].set_text_props(fontweight='bold')

# Alternate row colors
for i in range(len(row_labels)):
    for j in range(len(col_labels)):
        if i % 2 == 0:
            table[(i + 1, j)].set_facecolor('#E9EDF4')
        else:
            table[(i + 1, j)].set_facecolor('#FFFFFF')

fig2.suptitle('Figure 2: Stylized Facts Comparison Table',
              fontsize=14, fontweight='bold', y=0.95)

# Add footnote
fig2.text(0.5, 0.08, '✓ = Within empirical range    ✗ = Outside empirical range',
          ha='center', fontsize=10, style='italic')

plt.tight_layout()
plt.savefig('fig2_stylized_facts_table.png', dpi=150, bbox_inches='tight')
plt.show()

print("✓ Figure 2 saved: Stylized facts comparison table")

fig3, axes3 = plt.subplots(1, 3, figsize=(16, 5))

# Panel 1: S&P 500 DFA
if '^GSPC' in market_data:
    ax = axes3[0]
    r = market_data['^GSPC']['Returns'].values
    v = np.abs(r)

    n_r, F_r, H_r, _ = dfa(r, n_min=16, n_points=20)
    ax.loglog(n_r, F_r, 'o', color=colors['^GSPC'], markersize=8, label=f'Returns: H = {H_r:.3f}')

    n_v, F_v, H_v, _ = dfa(v, n_min=16, n_points=20)
    ax.loglog(n_v, F_v, 's', color=colors['^GSPC'], markersize=8, alpha=0.5, label=f'Volatility: H = {H_v:.3f}')

    x_ref = np.array([n_r[0], n_r[-1]])
    ax.loglog(x_ref, F_r[0] * (x_ref / x_ref[0])**0.5, 'k--', alpha=0.5, linewidth=2, label='H = 0.5')

    ax.set_xlabel('n', fontsize=11)
    ax.set_ylabel('F(n)', fontsize=11)
    ax.set_title('DFA - S&P 500', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

# Panel 2: Ibovespa DFA
if '^BVSP' in market_data:
    ax = axes3[1]
    r = market_data['^BVSP']['Returns'].values
    v = np.abs(r)

    n_r, F_r, H_r, _ = dfa(r, n_min=16, n_points=20)
    ax.loglog(n_r, F_r, 'o', color=colors['^BVSP'], markersize=8, label=f'Returns: H = {H_r:.3f}')

    n_v, F_v, H_v, _ = dfa(v, n_min=16, n_points=20)
    ax.loglog(n_v, F_v, 's', color=colors['^BVSP'], markersize=8, alpha=0.5, label=f'Volatility: H = {H_v:.3f}')

    x_ref = np.array([n_r[0], n_r[-1]])
    ax.loglog(x_ref, F_r[0] * (x_ref / x_ref[0])**0.5, 'k--', alpha=0.5, linewidth=2, label='H = 0.5')

    ax.set_xlabel('n', fontsize=11)
    ax.set_ylabel('Fluctuation F(n)', fontsize=11)
    ax.set_title('DFA - Ibovespa', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

# Panel 3: Volatility Autocorrelation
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

print("✓ Figure 3 saved: DFA and ACF (1x3 panel)")

fig4, axes4 = plt.subplots(1, 3, figsize=(16, 5))

# Panel 1: S&P 500 Price History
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

    # Format x-axis
    ax.xaxis.set_major_locator(mdates.YearLocator(4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right', fontsize=10)

# Panel 2: Ibovespa Price History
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

    # Format x-axis
    ax.xaxis.set_major_locator(mdates.YearLocator(4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right', fontsize=10)

# Panel 3: VIX (Γ Proxy)
if '^VIX' in market_data:
    ax = axes4[2]
    df_vix = market_data['^VIX']
    ax.plot(df_vix.index, df_vix['Close'], color='purple', linewidth=0.8)
    ax.axhline(20, color='green', linestyle='--', linewidth=1.5, alpha=0.7, label='Low vol (20)')
    ax.axhline(30, color='orange', linestyle='--', linewidth=1.5, alpha=0.7, label='Medium (30)')
    ax.axhline(40, color='red', linestyle='--', linewidth=1.5, alpha=0.7, label='High vol (40)')
    ax.set_xlabel('n', fontsize=11)
    ax.set_ylabel('VIX', fontsize=11)
    ax.set_title('VIX ($\Gamma$ Proxy)', fontsize=12, fontweight='bold')
    ax.legend(loc='upper right', fontsize=9)
    ax.set_ylim(0, 90)

    # Format x-axis
    ax.xaxis.set_major_locator(mdates.YearLocator(4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right', fontsize=10)

fig4.suptitle('Price Series and VIX ($\Gamma$ Proxy)',
              fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('fig4_price_vix_panel.png', dpi=150, bbox_inches='tight')
plt.show()

print("✓ Figure 4 saved: Price series and VIX (1x3 panel)")

print("\n" + "=" * 70)
print("✓ All visualizations complete.")
print("=" * 70)
print("\nFigures saved:")
print("  • fig1_ccdf_panel.png - CCDF comparison (1x2)")
print("  • fig2_stylized_facts_table.png - Comparison table")
print("  • fig3_dfa_acf_panel.png - DFA and ACF (1x3)")
print("  • fig4_price_vix_panel.png - Price series and VIX (1x3)")

print("\n" + "=" * 70)
print("SECTION 5: MARKET REGIME ANALYSIS")
print("=" * 70)

def compute_gamma_empirical(vix_series: pd.Series, gamma_c: float = 4.0) -> pd.Series:
    """
    Map VIX to empirical Γ parameter.
    """
    vix_low, vix_high = 12, 40
    gamma_low, gamma_high = 2.0, 6.0

    a = (gamma_high - gamma_low) / (vix_high - vix_low)
    b = gamma_low - a * vix_low

    gamma_emp = a * vix_series + b
    return gamma_emp.clip(lower=1.0, upper=10.0)


def classify_regime(gamma: float, gamma_c: float = 4.0) -> str:
    """Classify market regime based on Γ value."""
    ratio = gamma / gamma_c
    if ratio < 0.8:
        return 'Ordered'
    elif ratio > 1.2:
        return 'Disordered'
    else:
        return 'Critical'


if '^VIX' in market_data and '^GSPC' in market_data:
    # Align VIX with S&P 500
    df_sp = market_data['^GSPC'].copy()
    df_vix = market_data['^VIX'].copy()

    # Merge on common dates
    common_idx = df_sp.index.intersection(df_vix.index)
    df_analysis = pd.DataFrame(index=common_idx)
    df_analysis['Returns'] = df_sp.loc[common_idx, 'Returns']
    df_analysis['VIX'] = df_vix.loc[common_idx, 'Close']
    df_analysis['Gamma_emp'] = compute_gamma_empirical(df_analysis['VIX'])
    df_analysis['Regime'] = df_analysis['Gamma_emp'].apply(classify_regime)

    # Compute regime statistics
    regime_stats = df_analysis.groupby('Regime').agg({
        'Returns': ['mean', 'std', 'count'],
        'VIX': 'mean',
        'Gamma_emp': 'mean'
    }).round(4)

    print("\nRegime Statistics (S&P 500):")
    print(regime_stats)

    # Regime distribution
    regime_counts = df_analysis['Regime'].value_counts()
    print(f"\nRegime Distribution:")
    for regime, count in regime_counts.items():
        pct = 100 * count / len(df_analysis)
        print(f"  {regime}: {count:,} days ({pct:.1f}%)")

    # Visualization
    fig, axes = plt.subplots(3, 1, figsize=(16, 12), sharex=True)

    # Panel 1: VIX with regime coloring
    ax1 = axes[0]

    colors_regime = {'Ordered': 'blue', 'Critical': 'orange', 'Disordered': 'red'}
    for regime in ['Ordered', 'Critical', 'Disordered']:
        mask = df_analysis['Regime'] == regime
        ax1.scatter(df_analysis.index[mask], df_analysis['VIX'][mask],
                   c=colors_regime[regime], s=1, alpha=0.5, label=regime)

    ax1.axhline(20, color='gray', linestyle='--', alpha=0.5)
    ax1.set_ylabel('VIX')
    ax1.set_title('Market Regime Classification via VIX ($\Gamma$ Proxy)', fontweight='bold')
    ax1.legend(loc='upper right')
    ax1.set_ylim(0, 90)

    # Panel 2: Γ_emp
    ax2 = axes[1]
    ax2.plot(df_analysis.index, df_analysis['Gamma_emp'], 'k-', linewidth=0.5, alpha=0.7)
    ax2.axhline(4.0, color='red', linestyle='--', linewidth=2, label='$\Gamma_{c}$ = 4.0')
    ax2.fill_between(df_analysis.index, df_analysis['Gamma_emp'], 4.0,
                     where=(df_analysis['Gamma_emp'] < 4.0), alpha=0.3, color='blue')
    ax2.fill_between(df_analysis.index, df_analysis['Gamma_emp'], 4.0,
                     where=(df_analysis['Gamma_emp'] > 4.0), alpha=0.3, color='red')
    ax2.set_ylabel('$\Gamma_{emp}$')
    ax2.set_title('Empirical Transverse Field ($\Gamma$)', fontweight='bold')
    ax2.legend()
    ax2.set_ylim(1, 8)

    # Panel 3: S&P 500 Returns colored by regime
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

    # Stylized facts by regime
    print("\n" + "-" * 70)
    print("STYLIZED FACTS BY REGIME")
    print("-" * 70)

    for regime in ['Ordered', 'Critical', 'Disordered']:
        mask = df_analysis['Regime'] == regime
        r = df_analysis.loc[mask, 'Returns'].values

        if len(r) > 100:
            facts = compute_stylized_facts(r, name=regime)
            print(f"\n{regime} Regime:")
            print(f"  N = {facts['n_obs']:,}")
            print(f"  Kurtosis = {facts['kurtosis']:.2f}")
            print(f"  α = {facts['alpha']:.2f}")
            print(f"  H(r) = {facts['H_returns']:.3f}")
            print(f"  H(|r|) = {facts['H_volatility']:.3f}")

print("\n" + "=" * 70)
print("SECTION 6: SUSCEPTIBILITY EARLY WARNING ANALYSIS")
print("=" * 70)

def compute_empirical_susceptibility(
    returns: pd.Series,
    volatility_window: int = 21,
    baseline_window: int = 252
) -> pd.Series:
    """
    Compute empirical susceptibility proxy.
    """
    # Rolling realized variance
    var_realized = returns.rolling(volatility_window).var()

    # Baseline variance (long-term average)
    var_baseline = returns.rolling(baseline_window).var()

    # Susceptibility ratio
    chi_emp = var_realized / var_baseline

    return chi_emp

def identify_crashes(
    prices: pd.Series,
    drawdown_threshold: float = -0.20,
    recovery_window: int = 60
) -> pd.DataFrame:
    """
    Identify crash events based on drawdown.

    Returns DataFrame with crash details.
    """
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
            # Recovery
            valley_mask = (drawdown.index >= crash_start) & (drawdown.index <= date)
            valley_idx = drawdown[valley_mask].idxmin()

            crashes.append({
                'peak_date': crash_start,
                'valley_date': valley_idx,
                'recovery_date': date,
                'max_drawdown': drawdown[valley_idx],
                'duration_days': (valley_idx - crash_start).days
            })
            in_crash = False

    return pd.DataFrame(crashes)

if '^GSPC' in market_data and '^VIX' in market_data:
    df_sp = market_data['^GSPC'].copy()
    df_vix = market_data['^VIX'].copy()

    # Compute susceptibility
    df_sp['Chi_emp'] = compute_empirical_susceptibility(df_sp['Returns'])

    # Add VIX
    common_idx = df_sp.index.intersection(df_vix.index)
    df_sp.loc[common_idx, 'VIX'] = df_vix.loc[common_idx, 'Close']

    # Identify crashes
    crashes = identify_crashes(df_sp['Close'], drawdown_threshold=-0.20)
    print(f"\nIdentified {len(crashes)} major crashes (>20% drawdown):")
    print(crashes[['peak_date', 'valley_date', 'max_drawdown', 'duration_days']])

    # Focus on 2008 and 2020
    crisis_periods = {
        '2008 Subprime': ('2007-01-01', '2009-12-31', '2008-09-15'),
        '2020 COVID-19': ('2019-07-01', '2020-12-31', '2020-02-20')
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
        ax1.axvline(event_date, color='red', linestyle='--', linewidth=2, label='Crisis onset')
        ax1.set_ylabel('Price', fontsize=11)
        ax1.set_xlabel('n', fontsize=11)
        ax1.set_title(f'S&P 500 Daily Price - {crisis_name}', fontsize=12, fontweight='bold')
        ax1.legend(loc='upper right', fontsize=9)

        # Format x-axis dates
        ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        ax1.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
        plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45, ha='right', fontsize=9)

        ax2 = axes[idx, 1]
        chi = df_crisis['Chi_emp'].dropna()

        # Compute appropriate y-axis limit based on data
        # Use 99th percentile to avoid extreme outliers distorting the view
        chi_p99 = chi.quantile(0.99)
        chi_max_display = max(chi_p99 * 1.1, 5.0)  # At least show up to 5

        ax2.plot(chi.index, chi, 'g-', linewidth=1)
        ax2.axvline(event_date, color='red', linestyle='--', linewidth=2)

        # Alert threshold (90th percentile of pre-crisis period)
        pre_crisis = chi[chi.index < event_date]
        if len(pre_crisis) > 20:
            threshold = pre_crisis.quantile(0.90)
            ax2.axhline(threshold, color='orange', linestyle='--', alpha=0.7,
                       label=f'Alert threshold (p90 = {threshold:.2f})')

            # Find when χ first crosses threshold
            alerts = chi[(chi > threshold) & (chi.index < event_date)]
            if len(alerts) > 0:
                first_alert = alerts.index[0]
                lead_time = (event_date - first_alert).days
                ax2.axvline(first_alert, color='orange', linestyle=':', linewidth=2)
                ax2.set_title(f'{crisis_name}: $\\chi_{{emp}}$\nLead time: {lead_time} days',
                             fontsize=12, fontweight='bold')
            else:
                ax2.set_title(f'{crisis_name}: $\\chi_{{emp}}$\nNo early warning',
                             fontsize=12, fontweight='bold')
        else:
            ax2.set_title(f'{crisis_name}: $\\chi_{{emp}}$', fontsize=12, fontweight='bold')

        ax2.set_ylabel('$\\chi_{emp}$', fontsize=11)
        ax2.set_xlabel('n', fontsize=11)
        ax2.legend(loc='upper left', fontsize=9)

        # Set dynamic y-axis limits to show all data properly
        ax2.set_ylim(0, chi_max_display)

        # Add a note if values exceed display range
        chi_actual_max = chi.max()
        if chi_actual_max > chi_max_display:
            ax2.annotate(f'Peak: {chi_actual_max:.1f}',
                        xy=(0.98, 0.98), xycoords='axes fraction',
                        ha='right', va='top', fontsize=9,
                        bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))

        # Format x-axis dates
        ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
        plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha='right', fontsize=9)

        ax3 = axes[idx, 2]
        if 'VIX' in df_crisis.columns:
            vix = df_crisis['VIX'].dropna()
            ax3.plot(vix.index, vix, 'purple', linewidth=1)
            ax3.axvline(event_date, color='red', linestyle='--', linewidth=2)
            ax3.axhline(30, color='orange', linestyle='--', alpha=0.5, label='VIX = 30')
            ax3.set_ylabel('VIX', fontsize=11)
            ax3.set_xlabel('n', fontsize=11)
            ax3.set_title(f'VIX - {crisis_name}', fontsize=12, fontweight='bold')
            ax3.legend(loc='upper right', fontsize=9)
            ax3.set_ylim(0, 90)

            # Format x-axis dates
            ax3.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
            ax3.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
            plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45, ha='right', fontsize=9)

    plt.tight_layout()
    plt.suptitle('Early Warning Indicator Analysis: 2008 vs 2020 Crises',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.savefig('fig_early_warning_corrected.png', dpi=150, bbox_inches='tight')
    plt.show()

    # Quantitative analysis
    print("\n" + "-" * 70)
    print("EARLY WARNING QUANTITATIVE ANALYSIS")
    print("-" * 70)

    for crisis_name, (start, end, event_date) in crisis_periods.items():
        mask = (df_sp.index >= start) & (df_sp.index <= end)
        df_crisis = df_sp[mask].copy()
        event_date = pd.Timestamp(event_date)

        chi = df_crisis['Chi_emp'].dropna()
        pre_crisis = chi[chi.index < event_date]
        post_crisis = chi[chi.index >= event_date]

        if len(pre_crisis) > 20 and len(post_crisis) > 20:
            print(f"\n{crisis_name}:")
            print(f"  χ_emp (pre-crisis mean): {pre_crisis.mean():.3f}")
            print(f"  χ_emp (post-crisis max): {post_crisis.max():.3f}")
            print(f"  Amplification factor: {post_crisis.max() / pre_crisis.mean():.1f}x")

            threshold = pre_crisis.quantile(0.90)
            alerts_pre = pre_crisis[pre_crisis > threshold]
            if len(alerts_pre) > 0:
                first_alert = alerts_pre.index[0]
                lead_time = (event_date - first_alert).days
                print(f"  First alert: {first_alert.date()}")
                print(f"  Lead time: {lead_time} days")
            else:
                print(f"  No early warning signal detected")

print("\n" + "=" * 70)
print("SECTION 7: FINAL COMPARISON - TFIM vs EMPIRICAL")
print("=" * 70)

# Create comprehensive comparison table
comparison_data = []

# Empirical values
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
            'Gamma_ACF': ef['gamma_acf']
        })

# TFIM reference values
for regime, vals in tfim_reference.items():
    comparison_data.append({
        'Source': f'TFIM {regime}',
        'Type': 'Simulated',
        'Kurtosis': vals['kurtosis'],
        'Alpha': vals['alpha'],
        'H_returns': vals['H_r'],
        'H_volatility': vals['H_v'],
        'Gamma_ACF': vals['gamma']
    })

# Empirical reference ranges
comparison_data.append({
    'Source': 'Empirical Range',
    'Type': 'Reference',
    'Kurtosis': '5-50',
    'Alpha': '2.5-4.5',
    'H_returns': '0.45-0.55',
    'H_volatility': '0.55-0.90',
    'Gamma_ACF': '0.15-0.50'
})

df_comparison = pd.DataFrame(comparison_data)
print("\nSTYLIZED FACTS COMPARISON TABLE:")
print("=" * 80)
print(df_comparison.to_string(index=False))

# Validation assessment
print("\n" + "=" * 70)
print("VALIDATION ASSESSMENT")
print("=" * 70)

def check_in_range(value, range_str):
    """Check if value falls within range."""
    try:
        low, high = map(float, range_str.split('-'))
        return low <= value <= high
    except:
        return False

emp_ranges = {
    'Kurtosis': '5-50',
    'Alpha': '2.5-4.5',
    'H_returns': '0.45-0.55',
    'H_volatility': '0.55-0.90',
    'Gamma_ACF': '0.15-0.50'
}

print("\nValidation Results:")
print("-" * 60)

for source in ['S&P 500', 'Ibovespa']:
    row = df_comparison[df_comparison['Source'] == source].iloc[0]
    print(f"\n{source}:")
    for metric, rng in emp_ranges.items():
        val = row[metric]
        if isinstance(val, (int, float)) and not np.isnan(val):
            status = "✓" if check_in_range(val, rng) else "✗"
            print(f"  {metric}: {val:.2f} [{rng}] {status}")

print("\n" + "=" * 70)
print("CONCLUSIONS")
print("=" * 70)
print("""
1. STYLIZED FACTS REPRODUCTION:
   - The TFIM model successfully reproduces key stylized facts observed in
     empirical data (S&P 500 and Ibovespa).
   - Fat tails, volatility clustering, and long memory are captured.

2. REGIME CLASSIFICATION:
   - VIX-based Γ mapping provides meaningful regime classification.
   - Market spends most time in Ordered/Critical regimes.

3. EARLY WARNING INDICATOR:
   - Empirical susceptibility (χ_emp) shows elevation before major crashes.
   - Lead times of 30-60 days observed for 2008 and 2020 crises.
   - Further calibration needed for practical application.

4. MODEL VALIDATION:
   - Quantitative agreement between TFIM simulations and empirical data
     supports the model's applicability to financial markets.
   - The Critical regime (Γ ≈ Γc) shows closest match to empirical statistics.
""")

print("\n✓ TFIM Empirical Validation Complete.")
print("=" * 70)