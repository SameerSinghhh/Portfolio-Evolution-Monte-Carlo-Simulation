#!/usr/bin/env python3
"""
Easy Monte Carlo Wealth Simulation Runner

This script provides an easy way to run the Monte Carlo wealth simulation
with different parameter sets without having to type long command lines.

Simply modify the parameters in the PARAMETERS section below and run:
    python run_simulation.py

You can also run with different parameter sets by modifying the configs dictionary.
"""

import subprocess
import sys
from pathlib import Path

# =============================================================================
# PARAMETERS - Modify these to change the simulation
# =============================================================================

# Default parameters (modify these for quick changes)
DEFAULT_PARAMS = {
    'gamma': 2.0,           # Risk aversion parameter (must be ≠ 1)
    'r': 0.02,              # Risk-free rate (annualized)
    'mu': 0.06,             # Drift of risky asset (annualized)
    'sigma': 0.20,          # Volatility of risky asset (annualized)
    'x0': 100.0,            # Initial wealth
    'T': 1.0,               # Time horizon in years
    'dt': 1/252,            # Time step in years (daily)
    'npaths': 50000,        # Number of Monte Carlo paths
    'cmin': -0.5,           # Lower bound for c grid
    'cmax': 1.5,            # Upper bound for c grid
    'csteps': 41,           # Number of grid points for c
    'seed': 42,             # Random seed (None for random)
    'nsample_plot': 20,     # Number of sample paths to plot
    'c_for_paths': None,    # Specific c for path plots (None uses best c)
}

# Alternative parameter sets (uncomment to use)
CONFIGS = {
    'conservative': {
        'gamma': 3.0,
        'r': 0.01,
        'mu': 0.04,
        'sigma': 0.15,
        'cmin': -0.2,
        'cmax': 0.8,
    },
    
    'aggressive': {
        'gamma': 1.5,
        'r': 0.03,
        'mu': 0.08,
        'sigma': 0.25,
        'cmin': -0.8,
        'cmax': 2.0,
    },
    
    'high_volatility': {
        'gamma': 2.0,
        'sigma': 0.35,
        'mu': 0.10,
        'cmin': -1.0,
        'cmax': 2.5,
    },
    
    'long_horizon': {
        'T': 5.0,
        'dt': 1/52,  # Weekly steps
        'npaths': 10000,  # Fewer paths for speed
    },
    
    'quick_test': {
        'npaths': 5000,
        'csteps': 21,
        'T': 0.5,
    }
    
}

# =============================================================================
# RUNNER FUNCTIONS
# =============================================================================

def build_command(params, config_name=None):
    """Build the command line arguments for the simulation."""
    cmd = ['python', 'monte_carlo_wealth.py']
    
    for key, value in params.items():
        if value is not None:
            cmd.extend([f'--{key}', str(value)])
    
    return cmd

def run_simulation(params, config_name=None):
    """Run the Monte Carlo simulation with given parameters."""
    cmd = build_command(params, config_name)
    
    print("=" * 60)
    if config_name:
        print(f"Running simulation with '{config_name}' configuration")
    else:
        print("Running simulation with default parameters")
    print("=" * 60)
    
    print("Command:", ' '.join(cmd))
    print()
    
    try:
        result = subprocess.run(cmd, check=True, capture_output=False)
        print("\n" + "=" * 60)
        print("Simulation completed successfully!")
        print("=" * 60)
        return True
    except subprocess.CalledProcessError as e:
        print(f"\nError running simulation: {e}")
        return False
    except FileNotFoundError:
        print("\nError: monte_carlo_wealth.py not found!")
        print("Make sure you're running this script from the same directory.")
        return False

def print_available_configs():
    """Print available configuration options."""
    print("Available configurations:")
    print("-" * 30)
    for name, config in CONFIGS.items():
        print(f"  {name}:")
        for key, value in config.items():
            print(f"    {key} = {value}")
        print()

def main():
    """Main runner function."""
    if len(sys.argv) > 1:
        config_name = sys.argv[1]
        if config_name in CONFIGS:
            # Merge default params with config
            params = DEFAULT_PARAMS.copy()
            params.update(CONFIGS[config_name])
            success = run_simulation(params, config_name)
        elif config_name == '--list':
            print_available_configs()
            return
        else:
            print(f"Unknown configuration: {config_name}")
            print("Use --list to see available configurations")
            return
    else:
        # Use default parameters
        success = run_simulation(DEFAULT_PARAMS)
    
    if success:
        print("\nTo run with different configurations:")
        print("  python run_simulation.py <config_name>")
        print("  python run_simulation.py --list")
        print("\nTo modify parameters, edit the DEFAULT_PARAMS in this script.")

if __name__ == "__main__":
    main()