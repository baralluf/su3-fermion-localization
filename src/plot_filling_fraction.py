import numpy as np
import matplotlib.pyplot as plt
import time
import scipy.linalg as la
from scipy.integrate import cumulative_trapezoid
from concurrent.futures import ProcessPoolExecutor

from model import LatticeModel

# --- GLOBAL PARAMETERS ---
N_SITES = 500
BETA_VAL = 813 / 1064
CONST_DELTA = 1.0
CONST_HX = 1.0
CONST_KT = np.pi

# Broadening factor for the Lorentzian
LORENTZ_DELTA = 1 / 100

# Scanning parameters for Energy (lambda)
X_MAX = 4.6
STEP = 0.001

def calculate_eigensystem():
    """Generates the Hamiltonian and finds all eigenvalues and eigenvectors once."""
    model = LatticeModel(
        n_sites=N_SITES, 
        delta=CONST_DELTA,
        phi=0.0, 
        hx=CONST_HX, 
        beta=BETA_VAL, 
        kT=CONST_KT
    )
    H_dense = model.build_hamiltonian().toarray()
    
    # la.eigh returns eigenvalues and eigenvectors (columns)
    return la.eigh(H_dense)

# Global variables to hold the eigensystem so workers don't recalculate it
_eigenvalues = None
_abs_mag = None

def init_worker(evals, evecs):
    """Initializes the global variables inside each parallel worker."""
    global _eigenvalues, _abs_mag
    _eigenvalues = evals
    # Pre-calculate the absolute magnitude squared of the eigenvectors
    _abs_mag = np.abs(evecs)**2

def compute_density_of_states(lam):
    """
    Computes the Density of States (rho) for a specific energy lambda.
    Replicates the Mathematica Lorentzian broadening function.
    """
    # Calculate the Lorentzian factor for all eigenvalues simultaneously
    lorentzian = (1 / np.pi) * (LORENTZ_DELTA / ((lam - _eigenvalues)**2 + LORENTZ_DELTA**2))
    
    # Multiply by the probability magnitudes and sum over all states
    # Note: _abs_mag shape is (3*n_sites, 3*n_sites). We multiply column-wise.
    weighted_states = lorentzian * _abs_mag
    
    # Sum over all sites and all states, then normalize by n_sites
    rho = np.sum(weighted_states) / N_SITES
    return rho

if __name__ == "__main__":
    start_time = time.time()

    print("Diagonalizing Hamiltonian...")
    evals, evecs = calculate_eigensystem()

    # Dynamically calculate the maximum energy boundary based on the spectrum
    # We add a 0.3 buffer to capture the Lorentzian broadening tails
    x_max = np.max(np.abs(evals)) + 0.3
    
    # Create the energy scan array dynamically
    energy_vals = np.arange(-x_max, x_max + STEP, STEP)
    
    print(f"Spectrum bound found at E = {x_max:.2f}")
    print(f"Starting parallel computation of DOS for {len(energy_vals)} energy points...")
    
    # Use ProcessPoolExecutor to parallelize the DOS calculation
    with ProcessPoolExecutor(initializer=init_worker, initargs=(evals, evecs)) as executor:
        rho_vals = list(executor.map(compute_density_of_states, energy_vals))
        
    rho_array = np.array(rho_vals)
    
    print("Integrating Density of States to find Filling Fraction...")
    filling_fraction = cumulative_trapezoid(rho_array, energy_vals, initial=0)

# --- Plotting Section ---
    max_tick = int(np.floor(x_max))

    # ==========================================
    # Figure 1: Density of States (rho)
    # ==========================================
    fig1, ax1 = plt.subplots(figsize=(8, 4)) 
    
    ax1.plot(energy_vals, rho_array, color='blue', linewidth=1.5)
    
    # ax1.set_xlim(-x_max, x_max)
    # ax1.set_ylim(0, np.max(rho_array) * 1.1)
    
    ax1.set_xticks(np.arange(-max_tick, max_tick + 1, 1))
    ax1.set_xlabel(r'$\mu / J$', fontsize=14)
    ax1.set_ylabel(r'$\rho(\mu)$', fontsize=14)
    
    for spine in ax1.spines.values():
        spine.set_linewidth(1.5)
    ax1.tick_params(direction='in', length=6, width=1.5, colors='black', top=True, right=True)
    
    filename_dos = f'Density_Vs_Chemical_Potential_Delta{CONST_DELTA}_hx{CONST_HX}_kT{CONST_KT/np.pi:.2f}pi.pdf'
    fig1.savefig(filename_dos, format='pdf', bbox_inches='tight')
    print(f"Plot saved to {filename_dos}")


    # ==========================================
    # Figure 2: Filling Fraction (nu)
    # ==========================================
    fig2, ax2 = plt.subplots(figsize=(8, 4)) 
    
    ax2.plot(energy_vals, filling_fraction, color='black', linewidth=1.5)
    
    # ax2.set_xlim(-x_max, x_max)
    # ax2.set_ylim(-0.1, 3.1)
    
    ax2.set_xticks(np.arange(-max_tick, max_tick + 1, 1))
    ax2.set_xlabel(r'$\mu / J$', fontsize=14)
    ax2.set_yticks(np.arange(0, 4, 1))
    ax2.set_ylabel(r'$\nu$', fontsize=14)
    
    for spine in ax2.spines.values():
        spine.set_linewidth(1.5)
    ax2.tick_params(direction='in', length=6, width=1.5, colors='black', top=True, right=True)
    
    filename_filling = f'Filling_Vs_Chemical_Potential_Delta{CONST_DELTA}_hx{CONST_HX}_kT{CONST_KT/np.pi:.2f}pi.pdf'
    fig2.savefig(filename_filling, format='pdf', bbox_inches='tight')
    print(f"Plot saved to {filename_filling}")

    # --- Time Tracking ---
    elapsed = time.time() - start_time
    minutes = int(elapsed // 60)
    seconds = elapsed % 60
    print(f"The time taken is {minutes} minutes and {seconds:.2f} seconds")