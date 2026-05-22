import numpy as np
import matplotlib.pyplot as plt
import time
import scipy.linalg as la
from concurrent.futures import ProcessPoolExecutor

from model import LatticeModel

# --- GLOBAL SIMULATION PARAMETERS ---
# Choose which parameter to sweep: "delta", "hx", or "kT"
SWEEP_PARAMETER = "hx"

# Define the constants (these will be used for the parameters NOT being swept)
N_SITES = 50
BETA_VAL = 813 / 1064
CONST_DELTA = 1.0  # Used if sweeping hx or kT
CONST_HX = 3.0     # Used if sweeping delta or kT
CONST_KT = np.pi   # Used if sweeping delta or hx
N_STEPS = 25

def compute_spectrum_ipr(sweep_value):
    """
    Generates the Hamiltonian for a specific parameter value, 
    finds all eigenvalues/eigenvectors, and computes IPR.
    """
    # Dynamically assign the sweep parameter while keeping the others constant
    current_delta = sweep_value if SWEEP_PARAMETER == "delta" else CONST_DELTA
    current_hx = sweep_value if SWEEP_PARAMETER == "hx" else CONST_HX
    current_kT = sweep_value if SWEEP_PARAMETER == "kT" else CONST_KT
    
    model = LatticeModel(
        n_sites=N_SITES, 
        delta=current_delta,
        phi=0.0, 
        hx=current_hx, 
        beta=BETA_VAL, 
        kT=current_kT
    )
    
    H_dense = model.build_hamiltonian().toarray()
    eigenvalues, eigenvectors = la.eigh(H_dense)
    
    # Compute all IPRs simultaneously using the class method
    iprs = model.compute_ipr(eigenvectors)
    
    # Bind the sweep value, eigenvalues, and IPRs together
    sweep_array = np.full_like(eigenvalues, sweep_value)
    return np.column_stack((sweep_array, eigenvalues, iprs))


if __name__ == "__main__":
    start_time = time.time()

    # --- Setup the Boundaries Based on the Chosen Parameter ---
    if SWEEP_PARAMETER == "delta":
        b_val, e_val = 0, 4
        x_label = r'$\Delta$'
        # The filename will mention the constants
        filename = f'Energy_Vs_IPR_SweepDelta_hx{CONST_HX}_kT{CONST_KT/np.pi:.2f}pi.pdf'
    
    elif SWEEP_PARAMETER == "hx":
        b_val, e_val = 0, 4
        x_label = r'$h_x$'
        filename = f'Energy_Vs_IPR_Sweephx_Delta{CONST_DELTA}_kT{CONST_KT/np.pi:.2f}pi.pdf'
        
    elif SWEEP_PARAMETER == "kT":
        b_val, e_val = 0, 2 * np.pi
        x_label = r'$kT$'
        filename = f'Energy_Vs_IPR_SweepkT_Delta{CONST_DELTA}_hx{CONST_HX}.pdf'
    else:
        raise ValueError("SWEEP_PARAMETER must be 'delta', 'hx', or 'kT'")

    # Create the linear array of values to sweep
    sweep_values = np.linspace(b_val, e_val, N_STEPS + 1)

    print(f"Starting parameter sweep for {SWEEP_PARAMETER} with {N_STEPS} steps...")
    
    with ProcessPoolExecutor() as executor:
        results = list(executor.map(compute_spectrum_ipr, sweep_values))

    # Flatten the data structure
    data = np.vstack(results)

    # --- Plotting Section ---
    # AspectRatio -> 1/2 implies width=8, height=4
    fig, ax = plt.subplots(figsize=(8, 4)) 
    
    # Scatter plot with "rainbow" colormap, mapping IPR to color
    # Setting vmin=0.0 and vmax=1.0 to ensure standard color scaling
    scatter = ax.scatter(data[:, 0], data[:, 1], c=data[:, 2], cmap='rainbow', s=0.01, marker='.', vmin=0.0, vmax=1.0)
    
    # Set boundaries
    # ax.set_xlim(b_val, e_val)
    # ax.set_ylim(-6.3, 6.3) 
    
    # Formatting X-axis ticks
    if SWEEP_PARAMETER == "kT":
        ax.set_xticks([0, np.pi/2, np.pi, 3*np.pi/2, 2*np.pi])
        ax.set_xticklabels([r'$0$', r'$\pi/2$', r'$\pi$', r'$3\pi/2$', r'$2\pi$'], fontsize=12)
    else:
        # Standard integer ticks for hx and Delta
        ax.set_xticks(np.arange(b_val, e_val + 1, 1))
        
    # Set labels
    ax.set_xlabel(x_label, fontsize=14)
    ax.set_ylabel(r'$E/J$', fontsize=14)
    
    # Frame formatting
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
    ax.tick_params(direction='in', length=6, width=1.5, colors='black', top=True, right=True)
    
    # Add a colorbar
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('IPR', fontsize=12)
    cbar.ax.tick_params(direction='in', width=1.5)
    
    plt.savefig(filename, format='pdf', bbox_inches='tight')
    print(f"Plot saved to {filename}")

    elapsed = time.time() - start_time
    minutes = int(elapsed // 60)
    seconds = elapsed % 60
    print(f"The time taken is {minutes} minutes and {seconds:.2f} seconds")