import numpy as np
import matplotlib.pyplot as plt
import time
import scipy.linalg as la
from concurrent.futures import ProcessPoolExecutor

# Only import the LatticeModel class; it now has the IPR calculator built-in
from model import LatticeModel

def compute_spectrum_ipr(phi):
    """
    Generates the Hamiltonian for a specific phase phi, 
    finds all eigenvalues/eigenvectors, and computes IPR.
    """
    # Parameters from your Mathematica script: n=50, beta=813/1064, Delta=1.0, hx=0.0
    model = LatticeModel(n_sites=25, hx=0.0, delta=1.0, beta=813/1064, phi=phi)
    
    # Convert sparse to dense to find all eigenvalues and eigenvectors
    H_dense = model.build_hamiltonian().toarray()
    eigenvalues, eigenvectors = la.eigh(H_dense)
    
    # Use the highly optimized class method to compute all IPRs simultaneously
    iprs = model.compute_ipr(eigenvectors)
    
    # Bind the phi value, eigenvalues, and IPRs together for the scatter plot
    phi_array = np.full_like(eigenvalues, phi)
    return np.column_stack((phi_array, eigenvalues, iprs))

if __name__ == "__main__":
    # Setup the phase sweep parameters
    delta_step = 0.5
    phi_values = np.arange(-np.pi, np.pi + delta_step, delta_step)

    start_time = time.time()

    print("Starting phase parameter sweep and IPR calculation...")
    # Replicate the ParallelTable using CPU cores
    with ProcessPoolExecutor() as executor:
        results = list(executor.map(compute_spectrum_ipr, phi_values))

    # Flatten the data structure
    data = np.vstack(results)

    # --- Plotting Section ---
    # Replicate AspectRatio -> 0.6257 (Width=8, Height=5)
    fig, ax = plt.subplots(figsize=(8, 5)) 
    
    # Scatter plot with "rainbow" colormap (c=data[:, 2] targets the IPR column)
    scatter = ax.scatter(data[:, 0], data[:, 1], c=data[:, 2], cmap='rainbow', s=1.0, marker='.')
    
    # Set X-axis boundaries from -pi to pi
    ax.set_xlim(-np.pi, np.pi)
    
    # Replicate the specific frame ticks at pi intervals
    ax.set_xticks([-np.pi, -np.pi/2, 0, np.pi/2, np.pi])
    ax.set_xticklabels([r'$-\pi$', r'$-\pi/2$', r'$0$', r'$\pi/2$', r'$\pi$'], fontsize=12)
    ax.set_xlabel(r'$\varphi$', fontsize=14)
    ax.set_ylabel(r'$E/J$', fontsize=14)
    
    # Replicate FrameStyle -> Directive[Black, Thickness[tickthickness]]
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
        
    ax.tick_params(direction='in', length=6, width=1.5, colors='black', top=True, right=True)
    
    # Add a colorbar so the reader understands what the colors mean
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('IPR', fontsize=12)
    cbar.ax.tick_params(direction='in', width=1.5)
    
    # Exporting the figure as a high-quality vector graphic
    output_path = 'Energy_Vs_Phase_IPR.pdf'
    plt.savefig(output_path, format='pdf', bbox_inches='tight')
    print(f"Plot saved to {output_path}")

    # Replicate the Module time tracking
    elapsed = time.time() - start_time
    minutes = int(elapsed // 60)
    seconds = elapsed % 60
    print(f"The time taken is {minutes} minutes and {seconds:.2f} seconds")