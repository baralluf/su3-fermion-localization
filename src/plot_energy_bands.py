import numpy as np
import matplotlib.pyplot as plt
import time
import scipy.linalg as la
from concurrent.futures import ProcessPoolExecutor
from model import LatticeModel

# # Ensure the script can find your src folder
# src.path.append('../') 
# from src.model import LatticeModel

def compute_bands(beta):
    """
    Helper function for parallel processing.
    Generates the Hamiltonian for a specific beta and finds all eigenvalues.
    """
    # Initialize the model with parameters from the Mathematica script
    model = LatticeModel(n_sites=50, hx=3.0, delta=1.0, beta=beta)
    
    # For the full energy band spectrum, we convert the sparse matrix to a dense array
    # and use scipy.linalg.eigh, which is highly optimized for Hermitian matrices
    H_dense = model.build_hamiltonian().toarray()
    eigenvalues = la.eigvalsh(H_dense)
    
    # Create an array of (beta, energy) pairs for the scatter plot
    beta_array = np.full_like(eigenvalues, beta)
    return np.column_stack((beta_array, eigenvalues))

if __name__ == "__main__":
    # Setup the parameter grid equivalent to {\[Beta], 0, 1, \[Delta]}
    delta_step = 0.01
    beta_values = np.arange(0, 1 + delta_step, delta_step)

    start_time = time.time()

    # Replicate Mathematica's ParallelTable using available CPU cores
    print("Starting parallel computation...")
    with ProcessPoolExecutor() as executor:
        results = list(executor.map(compute_bands, beta_values))

    # Replicate the Flatten command to create a single 2D array of all data points
    data = np.vstack(results)

    # --- Plotting Section ---
    fig, ax = plt.subplots(figsize=(12, 6)) 
    
    # Using a very small point size (s=0.01) to replicate the high-density scatter plot
    ax.scatter(data[:, 0], data[:, 1], s=0.01, color='black', marker='.')
    
    # Set plot boundaries
    # ax.set_xlim(0, 1)
    # ax.set_ylim(-6, 6)

    ax.set_xlabel(r'$R_\lambda$', fontsize=14)
    ax.set_ylabel(r'$E/J$', fontsize=14)
    
    # Replicate FrameStyle -> Directive[Black, Thickness[graphthickness]]
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
        
    # Replicate FrameTicks and inner facing ticks
    ax.tick_params(direction='in', length=6, width=1.5, colors='black', top=True, right=True)
    
    # Exporting the figure as a high-quality vector graphic
    output_path = 'Energy_Bands_kT_pi2_hx_3.pdf'
    plt.savefig(output_path, format='pdf', bbox_inches='tight')
    print(f"Plot saved to {output_path}")

    # Replicate the Module time tracking
    elapsed = time.time() - start_time
    minutes = int(elapsed // 60)
    seconds = elapsed % 60
    print(f"The time taken is {minutes} minutes and {seconds:.2f} seconds")