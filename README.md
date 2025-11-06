# Monte Carlo Wealth Simulation

This project implements a Monte Carlo simulation for portfolio wealth under a constant-proportion policy using Euler-Maruyama discretization.

## Files

- `monte_carlo_wealth.py` - Main simulation script
- `run_simulation.py` - Easy-to-use runner script
- `README.md` - This file

## Quick Start

### Option 1: Easy Runner (Recommended)

Simply run with default parameters:
```bash
python run_simulation.py
```

Run with predefined configurations:
```bash
python run_simulation.py conservative
python run_simulation.py aggressive
python run_simulation.py high_volatility
python run_simulation.py long_horizon
python run_simulation.py quick_test
```

See all available configurations:
```bash
python run_simulation.py --list
```

### Option 2: Direct Command Line

Run the main script directly with custom parameters:
```bash
python monte_carlo_wealth.py --gamma 2.0 --r 0.02 --mu 0.06 --sigma 0.20 --x0 100 --T 1.0 --npaths 50000
```

## Customizing Parameters

### Method 1: Edit the Runner Script
Open `run_simulation.py` and modify the `DEFAULT_PARAMS` dictionary:

```python
DEFAULT_PARAMS = {
    'gamma': 2.0,           # Risk aversion parameter
    'r': 0.02,              # Risk-free rate
    'mu': 0.06,             # Drift of risky asset
    'sigma': 0.20,          # Volatility
    'x0': 100.0,            # Initial wealth
    'T': 1.0,               # Time horizon
    'npaths': 50000,        # Number of paths
    # ... other parameters
}
```

### Method 2: Add New Configurations
Add new configurations to the `CONFIGS` dictionary in `run_simulation.py`:

```python
CONFIGS = {
    'my_config': {
        'gamma': 1.5,
        'sigma': 0.30,
        'T': 2.0,
    },
    # ... other configs
}
```

## Outputs

The simulation generates:

1. **Visualizations** (PNG files):
   - `eu_vs_c.png` - Expected utility vs investment fraction
   - `sample_paths_c=X.XXX.png` - Sample wealth paths
   - `hist_XT_c=X.XXX.png` - Distribution of terminal wealth

2. **Data files**:
   - `eu_vs_c.csv` - Complete results for all c values
   - `summary_best_c.txt` - Summary of best results

3. **Console output**:
   - Best investment fraction c*
   - Expected utility estimate
   - Summary statistics

All outputs are saved in timestamped directories under `mc_outputs/`.

## Model Details

The simulation implements:

- **Risky asset**: dS_t = μS_t dt + σS_t dW_t
- **Risk-free asset**: dB_t = rB_t dt
- **Wealth process**: dX_t = (rX_t + (μ-r)π_t)dt + σπ_t dW_t
- **Constant-proportion policy**: π_t = cX_t
- **CRRA utility**: U(x) = x^(1-γ)/(1-γ)

Euler-Maruyama discretization:
X_{k+1} = X_k[1 + (r + c(μ-r))Δt + (cσ)√Δt Z_k]

## Requirements

- Python 3.7+
- NumPy
- Matplotlib

Install requirements:
```bash
pip install numpy matplotlib
```

## Examples

### Conservative Investor
```bash
python run_simulation.py conservative
```

### High Volatility Market
```bash
python run_simulation.py high_volatility
```

### Quick Test (faster, fewer paths)
```bash
python run_simulation.py quick_test
```

### Custom Parameters
```bash
python monte_carlo_wealth.py --gamma 3.0 --sigma 0.35 --T 2.0 --npaths 100000
```

## Contributors

- Sameer Singh
- Vasantha Eswar
- Rong Fang
- Karl Li
- Xuanxuan Zhang
- Guillermo Alvarez
- Yuqiong Wang