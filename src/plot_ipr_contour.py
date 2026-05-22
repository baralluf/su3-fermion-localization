import numpy as np
import matplotlib.pyplot as plt
import time
import scipy.linalg as la
from concurrent.futures import ProcessPoolExecutor

from model import LatticeModel

# --- GLOBAL SIMULATION PARAMETERS ---
N_SITES = 50
TARGET_IDX = 1
# TARGET_IDX = (2 * N_SITES) - 1   # Targets the 2/3 filling factor
DELTAS = [1.0, 1.0, 1.0]         # CapitalDelta1=3.0, CapitalDelta2=1.0, CapitalDelta3=3.0
BETA_VAL = 813 / 1064

def compute_grid_point(params):
    """
    Computes the IPR for a single (kT, hx) point on the grid for the target state.
    """
    kT, hx = params
    
    # Initialize model using the global parameters
    model = LatticeModel(
        n_sites=N_SITES, 
        delta=DELTAS,
        phi=[0.0, 0.0, 0.0],   
        hx=hx, 
        beta=BETA_VAL, 
        kT=kT
    )

    H_dense = model.build_hamiltonian().toarray()
    _, eigenvectors = la.eigh(H_dense)
    
    # Extract the target eigenvector and compute IPR
    target_evec = eigenvectors[:, TARGET_IDX].reshape(-1, 1)
    ipr = model.compute_ipr(target_evec)[0]
    
    return ipr

    H_dense = model.build_hamiltonian().toarray()
    
    # We use eigh because we need exactly the target state in the sorted spectrum
    _, eigenvectors = la.eigh(H_dense)
    
    # Dynamically calculate the target index based on n_sites
    # Subtract 1 because Python is 0-indexed
    target_idx = 1  # (2 * n_sites) - 1
    
    # Extract just that one eigenvector and format it as a 2D column array for the IPR function
    target_evec = eigenvectors[:, target_idx].reshape(-1, 1)
    
    # Compute IPR and return the float value
    ipr = model.compute_ipr(target_evec)[0]
    
    return ipr

if __name__ == "__main__":
    start_time = time.time()

    # Setup the scanning boundaries: bx=0, ex=2*pi, nx=50; by=0, ey=4, ny=50
    nx = 20
    ny = 20
    kT_vals = np.linspace(0, 2 * np.pi, nx)
    hx_vals = np.linspace(0, 4, ny)
    
    # Create the 2D grid
    KT, HX = np.meshgrid(kT_vals, hx_vals)
    
    # Flatten the grid pairs to feed into the parallel processor
    params_list = np.column_stack((KT.ravel(), HX.ravel()))

    print(f"Starting parallel computation for {len(params_list)} grid points...")
    
    with ProcessPoolExecutor() as executor:
        # executor.map preserves the exact order, which is necessary for reshaping later
        results = list(executor.map(compute_grid_point, params_list))

    # Reshape the flat list of IPR results back into the nx by ny grid shape
    IPR_grid = np.array(results).reshape(KT.shape)

    # --- Plotting Section ---
    fig, ax = plt.subplots(figsize=(8, 6)) 
    
    # Replicate ListContourPlot with 20 contours and the Rainbow colormap
    # contour = ax.contourf(KT, HX, IPR_grid, levels=20, cmap='rainbow')

    # Define 20 fixed levels strictly between 0.0 and 1.0
    fixed_levels = np.linspace(0.0, 1.0, 21)
    
    # Lock the colormap boundaries (vmin/vmax) and apply the fixed levels
    contour = ax.contourf(KT, HX, IPR_grid, levels=fixed_levels, cmap='rainbow', vmin=0.0, vmax=1.0)

    
    # Set boundaries
    ax.set_xlim(0, 2 * np.pi)
    ax.set_ylim(0, 4)
    
    # Replicate X-Axis ticks at pi/2 intervals
    ax.set_xticks([0, np.pi/2, np.pi, 3*np.pi/2, 2*np.pi])
    ax.set_xticklabels([r'$0$', r'$\pi/2$', r'$\pi$', r'$3\pi/2$', r'$2\pi$'], fontsize=12)
    ax.set_xlabel(r'$kT$', fontsize=14)
    
    # Replicate Y-Axis ticks
    ax.set_yticks([0, 1, 2, 3, 4])
    ax.set_ylabel(r'$h_x$', fontsize=14)
    
    # Frame formatting
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
    ax.tick_params(direction='in', length=6, width=1.5, colors='black', top=True, right=True)
    
    # Add colorbar
    cbar = plt.colorbar(contour, ax=ax)
    cbar.set_label('IPR', fontsize=12)
    cbar.ax.tick_params(direction='in', width=1.5)
    
# Dynamic filename using f-strings
    # We add 1 back to TARGET_IDX to match your physical filling factor numbering (nu)
    # DELTAS[1] targets Delta2, DELTAS[0] targets Delta1
    filename = f'IPR_Contour_nu{TARGET_IDX + 1}_Delta{int(DELTAS[1])}_{int(DELTAS[0])}.pdf'
    
    plt.savefig(filename, format='pdf', bbox_inches='tight')
    print(f"Plot saved to {filename}")

    # output_path = 'IPR_Contour_nu1000_Delta1_3.pdf'
    # plt.savefig(output_path, format='pdf', bbox_inches='tight')
    # print(f"Plot saved to {output_path}")

    elapsed = time.time() - start_time
    minutes = int(elapsed // 60)
    seconds = elapsed % 60
    print(f"The time taken is {minutes} minutes and {seconds:.2f} seconds")