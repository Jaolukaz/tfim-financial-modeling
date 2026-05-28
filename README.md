  # Transverse-Field Ising Model for Financial Markets

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Replication package for the paper:

> **Carvalho, J.L.P., Lima, L.S. (2026).** Transverse-Field Ising Model as a Framework for Financial Markets. *Physica A: Statistical Mechanics and its Applications*.

## Overview

This repository provides a complete Python implementation of the Transverse-Field Ising Model (TFIM) under mean-field approximation, applied to financial market dynamics. The model captures collective behavior in markets through two competing mechanisms:

- **Ferromagnetic coupling (J)**: Drives herding behavior among market participants
- **Transverse field (Γ)**: Promotes independent decision-making

The quantum phase transition between ordered and disordered phases maps onto regime changes between trending and efficient market conditions.

## Key Features

- Mean-field TFIM implementation with full parameter control
- Reproduction of financial stylized facts:
  - Fat-tailed return distributions (tail exponent α ≈ 3)
  - Absence of linear autocorrelation in returns
  - Persistent volatility clustering
- Critical behavior analysis with susceptibility divergence (γ ≈ 1.00)
- Illustrative empirical application against S&P 500 and Ibovespa (2000-2024)
- Early warning indicator based on rolling-window variance

## Installation

### Requirements

- Python 3.8 or higher
- Dependencies listed in `requirements.txt`

### Setup

```bash
# Clone the repository
git clone https://github.com/Jaolukaz/tfim-financial-modeling.git
cd tfim-financial-modeling

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Basic Example

```python
from tfim import TFIMParameters, TFIMMarketModel

# Define model parameters
params = TFIMParameters(
    J=1.0,       # Exchange coupling
    z=4,         # Coordination number
    Gamma=2.0,   # Transverse field strength
    beta=2.0,    # Inverse temperature
    h0=0.0,      # Static external field
    h1=0.05,     # Oscillating field amplitude
    omega=0.1    # Field frequency
)

# Initialize and run model
model = TFIMMarketModel(params)
time, magnetization = model.iterate(n_steps=10000, m0=0.5, n_transient=1000)

# Compute returns
returns = model.compute_returns(method='difference')

# Calculate susceptibility
chi = model.susceptibility(h=0.0)
```

### Running the Full Analysis

The main script reproduces all results from the paper:

```bash
python tfim.py
```

This generates:
- Phase diagram and critical behavior analysis
- Stylized facts validation (fat tails, volatility clustering)
- Illustrative empirical comparison with S&P 500 and Ibovespa
- Early warning indicator analysis for 2008 and 2020 crises

## Model Parameters

| Parameter | Symbol | Description | Default |
|-----------|--------|-------------|---------|
| `J` | J | Exchange coupling strength | 1.0 |
| `z` | z | Coordination number | 4 |
| `Gamma` | Γ | Transverse field strength | 1.0 |
| `beta` | β | Inverse temperature | 2.0 |
| `h0` | h₀ | Static external field | 0.0 |
| `h1` | h₁ | Oscillating field amplitude | 0.0 |
| `omega` | ω | Field oscillation frequency | 0.1 |

### Critical Point

The quantum phase transition occurs at:

```
Γc = z × J
```

For default parameters (z=4, J=1.0), the critical point is Γc = 4.0.

### Regime Classification

| Regime | Condition | Market Interpretation |
|--------|-----------|----------------------|
| Ordered | Γ < Γc | Trending, herding-dominated |
| Critical | Γ ≈ Γc | Enhanced fluctuations, fragility |
| Disordered | Γ > Γc | Efficient, independent decisions |

## Output

The script generates several figures:

| Figure | Description |
|--------|-------------|
| Phase diagram | Order parameter m vs. Γ/Γc |
| Susceptibility | χ divergence at criticality |
| Bifurcation diagram | Dynamical regimes |
| Return distributions | Fat tails and CCDF |
| Volatility clustering | ACF of absolute returns |
| Early warning | Susceptibility before 2008/2020 crises |

## Data Sources

Empirical data is automatically downloaded via `yfinance`:

- **S&P 500** (`^GSPC`): 2000-2024
- **Ibovespa** (`^BVSP`): 2000-2024
- **VIX** (`^VIX`): Used as proxy for transverse field Γ

## Citation

If you use this code in your research, please cite:

```bibtex
@article{carvalho2026tfim,
  title={Transverse-Field Ising Model as a Framework for Financial Markets},
  author={Carvalho, Jo{\~a}o Lucas de Pinho and Lima, Leonardo dos Santos},
  journal={Physica A: Statistical Mechanics and its Applications},
  year={2026},
  publisher={Elsevier}
}
```

## Authors

- **João Lucas de Pinho Carvalho** - Department of Mathematics, CEFET-MG, Belo Horizonte, Brazil
- **Leonardo dos Santos Lima** - Department of Physics, CEFET-MG, Belo Horizonte, Brazil

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

This research was supported by CAPES (Coordenação de Aperfeiçoamento de Pessoal de Nível Superior), Brazil.
