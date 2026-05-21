import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib.pyplot as plt
from typing import Tuple

class LatticeModel:
    """
    Simulates a 1D lattice system with internal SU(3) degrees of freedom.
    Computes the Hamiltonian, eigenstates, and Inverse Participation Ratio (IPR).
    """
    def __init__(self, n_sites: int, j_hop: float = 1.0, delta: float = 1.0, hx: float = 3.0, beta: float = 0.5):
        self.n_sites = n_sites
        self.j_hop = j_hop
        self.delta = delta
        self.hx = hx
        self.beta = beta
        
    def build_hamiltonian(self) -> sp.csr_matrix:
        """
        Constructs the tight-binding Hamiltonian sparse matrix.
        Returns:
            scipy.sparse.csr_matrix: The Hamiltonian matrix.
        """
        dim = 3 * self.n_sites
        H = sp.dok_matrix((dim, dim), dtype=np.complex128)
        
        for i in range(self.n_sites):
            # On-site energies and SU(3) mixing
            for alpha in range(3):
                idx = 3 * i + alpha
                # Diagonal terms
                onsite_potential = self.delta * np.cos(2 * np.pi * self.beta * i)
                H[idx, idx] = onsite_potential
                
                # Mixing between internal states
                if alpha < 2:
                    H[idx, idx + 1] = -self.hx / np.sqrt(2)
                    H[idx + 1, idx] = -self.hx / np.sqrt(2)
                    
            # Nearest neighbor hopping
            if i < self.n_sites - 1:
                for alpha in range(3):
                    idx = 3 * i + alpha
                    H[idx, idx + 3] = -self.j_hop
                    H[idx + 3, idx] = -self.j_hop
                    
        return H.tocsr()

    def solve_eigensystem(self, k: int = 50) -> Tuple[np.ndarray, np.ndarray]:
        """
        Finds the lowest k eigenvalues and eigenvectors using Arnoldi methods.
        """
        H = self.build_hamiltonian()
        # spla.eigsh is highly optimized for large sparse matrices
        eigenvalues, eigenvectors = spla.eigsh(H, k=k, sigma=0.0, which='LM')
        return eigenvalues, eigenvectors

    def compute_ipr(self, eigenvectors: np.ndarray) -> np.ndarray:
        """
        Computes the Inverse Participation Ratio (IPR) to measure localization.
        """
        prob_density = np.abs(eigenvectors)**2
        ipr = np.sum(prob_density**2, axis=0)
        return ipr

if __name__ == "__main__":
    # Example execution generating the visualization
    model = LatticeModel(n_sites=500, beta=0.618)
    evals, evecs = model.solve_eigensystem(k=100)
    ipr_vals = model.compute_ipr(evecs)
    
    plt.figure(figsize=(8, 6))
    plt.scatter(evals, ipr_vals, c=ipr_vals, cmap='viridis', alpha=0.8)
    plt.colorbar(label='IPR Magnitude')
    plt.xlabel('Energy')
    plt.ylabel('Inverse Participation Ratio')
    plt.title('Localization Transition: IPR vs Energy')
    plt.grid(True, linestyle=':')
    plt.show()