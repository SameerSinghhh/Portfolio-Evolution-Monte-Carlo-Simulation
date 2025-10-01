#!/usr/bin/env python3
"""
Monte Carlo Wealth Simulation with Constant-Proportion Policy

This script simulates portfolio wealth under a constant-proportion policy using 
Euler-Maruyama discretization, estimates expected utility for each candidate 
fraction c, and produces clear visualizations.

Model:
- Risky asset: dS_t = μS_t dt + σS_t dW_t
- Risk-free asset: dB_t = rB_t dt  
- Wealth process: dX_t = (rX_t + (μ-r)π_t)dt + σπ_t dW_t
- Constant-proportion policy: π_t = cX_t where c ∈ R
- CRRA utility: U(x) = x^(1-γ)/(1-γ) for γ ≠ 1

Under constant c, the wealth SDE becomes:
dX_t = X_t[r + c(μ-r)]dt + X_t(cσ)dW_t

Euler-Maruyama discretization:
X_{k+1} = X_k[1 + (r + c(μ-r))Δt + (cσ)√Δt Z_k]

Note: This script intentionally stays within class material using purely 
Monte Carlo + EM methods. For large Δt or extreme c values, the bracket 
might become negative - smaller Δt is advised for stability.

Usage:
    python monte_carlo_wealth.py \\
      --gamma 2.0 --r 0.02 --mu 0.06 --sigma 0.20 \\
      --x0 100 --T 1.0 --dt 0.00396825397 --npaths 50000 \\
      --cmin -0.5 --cmax 1.5 --csteps 41 \\
      --seed 42 --nsample_plot 20
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import datetime
from typing import Tuple, Optional


def simulate_wealth_paths(x0: float, r: float, mu: float, sigma: float, 
                         c: float, T: float, dt: float, npaths: int, 
                         rng: np.random.Generator) -> np.ndarray:
    """
    Simulate wealth paths using Euler-Maruyama discretization.
    
    Args:
        x0: Initial wealth
        r: Risk-free rate
        mu: Drift of risky asset
        sigma: Volatility of risky asset
        c: Fraction of wealth invested in risky asset
        T: Time horizon
        dt: Time step
        npaths: Number of Monte Carlo paths
        rng: Random number generator
        
    Returns:
        2D array of shape (n_steps+1, npaths) containing full wealth paths
    """
    n_steps = int(T / dt)
    
    # Precompute constants for speed
    drift_term = (r + c * (mu - r)) * dt
    diffusion_term = c * sigma * np.sqrt(dt)
    
    # Initialize wealth array
    X = np.zeros((n_steps + 1, npaths))
    X[0, :] = x0
    
    # Generate all random numbers at once
    Z = rng.standard_normal((n_steps, npaths))
    
    # Euler-Maruyama update
    for k in range(n_steps):
        X[k+1, :] = X[k, :] * (1 + drift_term + diffusion_term * Z[k, :])
    
    return X


def crra_utility(x: np.ndarray, gamma: float) -> np.ndarray:
    """
    Compute CRRA utility function U(x) = x^(1-γ)/(1-γ).
    
    Args:
        x: Wealth values (must be positive)
        gamma: Risk aversion parameter (must be ≠ 1)
        
    Returns:
        Utility values. Returns NaN for non-positive x values.
    """
    # CRRA is undefined for non-positive wealth
    mask = x > 0
    utility = np.full_like(x, np.nan)
    utility[mask] = x[mask]**(1 - gamma) / (1 - gamma)
    return utility


def estimate_expected_utility(XT: np.ndarray, gamma: float) -> float:
    """
    Estimate expected utility E[U(X_T)] using Monte Carlo.
    
    Args:
        XT: Terminal wealth values
        gamma: Risk aversion parameter
        
    Returns:
        Monte Carlo estimate of expected utility
    """
    utilities = crra_utility(XT, gamma)
    return np.nanmean(utilities)


def validate_args(args: argparse.Namespace) -> None:
    """Validate command line arguments."""
    if args.gamma == 1.0:
        raise ValueError("gamma must not equal 1.0")
    if args.dt <= 0:
        raise ValueError("dt must be positive")
    if args.T <= 0:
        raise ValueError("T must be positive")
    if args.npaths <= 0:
        raise ValueError("npaths must be positive")
    if args.csteps <= 1:
        raise ValueError("csteps must be greater than 1")
    if args.sigma < 0:
        raise ValueError("sigma must be non-negative")


def main():
    parser = argparse.ArgumentParser(description="Monte Carlo Wealth Simulation")
    
    # Required parameters
    parser.add_argument("--gamma", type=float, default=2.0,
                       help="Risk aversion parameter (must be ≠ 1)")
    
    # Market parameters
    parser.add_argument("--r", type=float, default=0.02,
                       help="Risk-free rate (annualized)")
    parser.add_argument("--mu", type=float, default=0.06,
                       help="Drift of risky asset (annualized)")
    parser.add_argument("--sigma", type=float, default=0.20,
                       help="Volatility of risky asset (annualized)")
    
    # Simulation parameters
    parser.add_argument("--x0", type=float, default=100.0,
                       help="Initial wealth")
    parser.add_argument("--T", type=float, default=1.0,
                       help="Time horizon in years")
    parser.add_argument("--dt", type=float, default=1/252,
                       help="Time step in years")
    parser.add_argument("--npaths", type=int, default=50_000,
                       help="Number of Monte Carlo paths")
    
    # Grid search parameters
    parser.add_argument("--cmin", type=float, default=-0.5,
                       help="Lower bound for c grid")
    parser.add_argument("--cmax", type=float, default=1.5,
                       help="Upper bound for c grid")
    parser.add_argument("--csteps", type=int, default=41,
                       help="Number of grid points for c")
    
    # Optional parameters
    parser.add_argument("--seed", type=int, default=None,
                       help="Random seed for reproducibility")
    parser.add_argument("--outdir", type=str, default="./mc_outputs",
                       help="Output directory")
    parser.add_argument("--nsample_plot", type=int, default=20,
                       help="Number of sample paths to plot")
    parser.add_argument("--c_for_paths", type=float, default=None,
                       help="Specific c value for path plots (uses best c if not provided)")
    
    args = parser.parse_args()
    validate_args(args)
    
    # Set up random number generator
    if args.seed is not None:
        rng = np.random.default_rng(args.seed)
        print(f"Using seed: {args.seed}")
    else:
        rng = np.random.default_rng()
        print(f"Using random seed: {rng.bit_generator.state['state']['state']}")
    
    # Create output directory with timestamp
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir = Path(args.outdir) / timestamp
    outdir.mkdir(parents=True, exist_ok=True)
    
    print(f"Output directory: {outdir}")
    
    # Print input parameters
    print("\nInput Parameters:")
    print(f"  γ (gamma): {args.gamma}")
    print(f"  r (risk-free rate): {args.r}")
    print(f"  μ (drift): {args.mu}")
    print(f"  σ (volatility): {args.sigma}")
    print(f"  X₀ (initial wealth): {args.x0}")
    print(f"  T (horizon): {args.T}")
    print(f"  Δt (time step): {args.dt}")
    print(f"  npaths: {args.npaths}")
    print(f"  c grid: [{args.cmin}, {args.cmax}] with {args.csteps} points")
    
    # Create c grid
    c_grid = np.linspace(args.cmin, args.cmax, args.csteps)
    
    # Storage for results
    eu_grid = np.zeros_like(c_grid)
    mean_XT_grid = np.zeros_like(c_grid)
    std_XT_grid = np.zeros_like(c_grid)
    median_XT_grid = np.zeros_like(c_grid)
    frac_XT_le_zero_grid = np.zeros_like(c_grid)
    
    print(f"\nRunning Monte Carlo simulation for {len(c_grid)} values of c...")
    
    # Grid search over c
    for i, c in enumerate(c_grid):
        # Simulate paths
        X = simulate_wealth_paths(args.x0, args.r, args.mu, args.sigma, 
                                 c, args.T, args.dt, args.npaths, rng)
        
        # Terminal wealth
        XT = X[-1, :]
        
        # Compute expected utility
        eu_grid[i] = estimate_expected_utility(XT, args.gamma)
        
        # Summary statistics
        mean_XT_grid[i] = np.mean(XT)
        std_XT_grid[i] = np.std(XT)
        median_XT_grid[i] = np.median(XT)
        frac_XT_le_zero_grid[i] = np.mean(XT <= 0)
        
        if (i + 1) % 10 == 0:
            print(f"  Completed {i + 1}/{len(c_grid)}")
    
    # Find best c
    best_idx = np.nanargmax(eu_grid)
    c_star = c_grid[best_idx]
    eu_star = eu_grid[best_idx]
    
    print(f"\nResults:")
    print(f"  Best c*: {c_star:.4f}")
    print(f"  Estimated E[U(X_T)]: {eu_star:.6f}")
    
    # Summary statistics for best c
    print(f"\nSummary statistics for c* = {c_star:.4f}:")
    print(f"  Mean X_T: {mean_XT_grid[best_idx]:.2f}")
    print(f"  Std X_T: {std_XT_grid[best_idx]:.2f}")
    print(f"  Median X_T: {median_XT_grid[best_idx]:.2f}")
    print(f"  Min X_T: {np.min(XT):.2f}")
    print(f"  Max X_T: {np.max(XT):.2f}")
    print(f"  % X_T ≤ 0: {frac_XT_le_zero_grid[best_idx]*100:.2f}%")
    
    # Save CSV results
    csv_data = np.column_stack([
        c_grid, eu_grid, mean_XT_grid, std_XT_grid, 
        median_XT_grid, frac_XT_le_zero_grid
    ])
    csv_path = outdir / "eu_vs_c.csv"
    np.savetxt(csv_path, csv_data, 
               delimiter=",", header="c,expected_utility,mean_XT,std_XT,median_XT,frac_XT_le_zero",
               fmt="%.6f")
    
    # Save summary text
    summary_path = outdir / "summary_best_c.txt"
    with open(summary_path, 'w') as f:
        f.write("Monte Carlo Wealth Simulation Results\n")
        f.write("=" * 40 + "\n\n")
        f.write(f"Parameters:\n")
        f.write(f"  γ = {args.gamma}, r = {args.r}, μ = {args.mu}, σ = {args.sigma}\n")
        f.write(f"  X₀ = {args.x0}, T = {args.T}, Δt = {args.dt}\n")
        f.write(f"  npaths = {args.npaths}\n\n")
        f.write(f"Best c* = {c_star:.4f}\n")
        f.write(f"Estimated E[U(X_T)] = {eu_star:.6f}\n\n")
        f.write(f"Terminal wealth statistics:\n")
        f.write(f"  Mean: {mean_XT_grid[best_idx]:.2f}\n")
        f.write(f"  Std: {std_XT_grid[best_idx]:.2f}\n")
        f.write(f"  Median: {median_XT_grid[best_idx]:.2f}\n")
        f.write(f"  % ≤ 0: {frac_XT_le_zero_grid[best_idx]*100:.2f}%\n")
    
    # Create visualizations
    print(f"\nGenerating visualizations...")
    
    # Figure 1: Expected Utility vs c
    plt.figure(figsize=(10, 6))
    plt.plot(c_grid, eu_grid, 'b-', linewidth=2, label='Estimated E[U(X_T)]')
    plt.axvline(c_star, color='r', linestyle='--', alpha=0.7, label=f'Best c* = {c_star:.3f}')
    plt.scatter([c_star], [eu_star], color='r', s=100, zorder=5)
    plt.xlabel('c (fraction in risky asset)')
    plt.ylabel('Estimated E[U(X_T)]')
    plt.title(f'Expected Utility vs Investment Fraction\nγ={args.gamma}, r={args.r}, μ={args.mu}, σ={args.sigma}, T={args.T}, Δt={args.dt:.4f}, npaths={args.npaths}')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(outdir / "eu_vs_c.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # Choose c for path plots
    c_plot = args.c_for_paths if args.c_for_paths is not None else c_star
    
    # Simulate paths for plotting
    X_plot = simulate_wealth_paths(args.x0, args.r, args.mu, args.sigma, 
                                  c_plot, args.T, args.dt, args.npaths, rng)
    
    # Figure 2: Sample Wealth Paths
    plt.figure(figsize=(12, 8))
    n_plot = min(args.nsample_plot, args.npaths)
    time_grid = np.linspace(0, args.T, X_plot.shape[0])
    
    for i in range(n_plot):
        plt.plot(time_grid, X_plot[:, i], alpha=0.7, linewidth=0.8)
    
    plt.xlabel('Time (years)')
    plt.ylabel('Wealth')
    plt.title(f'Sample Wealth Paths for c = {c_plot:.3f}\n(n={n_plot} paths shown)')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(outdir / f"sample_paths_c={c_plot:.3f}.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # Figure 3: Distribution of Terminal Wealth
    plt.figure(figsize=(10, 6))
    XT_plot = X_plot[-1, :]
    XT_positive = XT_plot[XT_plot > 0]
    
    plt.hist(XT_positive, bins=100, alpha=0.7, density=True, 
             label=f'Positive X_T (n={len(XT_positive)})')
    plt.axvline(np.median(XT_plot), color='r', linestyle='--', 
                label=f'Median = {np.median(XT_plot):.2f}')
    plt.xlabel('Terminal Wealth X_T')
    plt.ylabel('Density')
    plt.title(f'Distribution of Terminal Wealth for c = {c_plot:.3f}\n'
              f'({np.mean(XT_plot <= 0)*100:.1f}% ≤ 0)')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(outdir / f"hist_XT_c={c_plot:.3f}.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\nOutputs saved to: {outdir}")
    print(f"  - eu_vs_c.png")
    print(f"  - sample_paths_c={c_plot:.3f}.png")
    print(f"  - hist_XT_c={c_plot:.3f}.png")
    print(f"  - eu_vs_c.csv")
    print(f"  - summary_best_c.txt")


if __name__ == "__main__":
    main()