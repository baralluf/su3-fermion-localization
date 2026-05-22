import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

class LatticeModel:
    """
    Simulates a 1D lattice system with internal SU(3) degrees of freedom.
    Computes the Hamiltonian, eigenstates, and Inverse Participation Ratio (IPR).
    """
    def __init__(self, n_sites: int, j_hop: float = 1.0, delta=1.0, hx: float = 3.0, beta: float = 0.5, phi=0.0, kT: float = 0.0):
        self.n_sites = n_sites
        self.j_hop = j_hop
        self.hx = hx
        self.beta = beta
        self.kT = kT  # The Peierls synthetic phase
        
        # Allow delta and phi to be either a single float or a list of 3 floats
        self.delta = [delta] * 3 if isinstance(delta, (int, float)) else delta
        self.phi = [phi] * 3 if isinstance(phi, (int, float)) else phi
        
    def build_hamiltonian(self) -> sp.csr_matrix:
        """Constructs the tight-binding Hamiltonian sparse matrix."""
        dim = 3 * self.n_sites
        H = sp.dok_matrix((dim, dim), dtype=np.complex128)
        
        for i in range(self.n_sites):
            # On-site energies and SU(3) mixing
            for alpha in range(3):
                idx = 3 * i + alpha
                
                # Apply the specific delta and phi for this internal state
                onsite_potential = self.delta[alpha] * np.cos(2 * np.pi * self.beta * i - self.phi[alpha])
                H[idx, idx] = onsite_potential
                
                # Mixing between internal states
                if alpha < 2:
                    H[idx, idx + 1] = -self.hx / np.sqrt(2)
                    H[idx + 1, idx] = -self.hx / np.sqrt(2)
                    
            # Nearest neighbor hopping with Peierls phase substitution
            if i < self.n_sites - 1:
                for alpha in range(3):
                    idx = 3 * i + alpha
                    
                    # Applying the e^(+/- i kT a) phase logic from the Mathematica J matrix (assuming a=1.0)
                    if alpha == 0:
                        phase = np.exp(-1j * self.kT)
                    elif alpha == 1:
                        phase = 1.0
                    else: # alpha == 2
                        phase = np.exp(1j * self.kT)
                        
                    H[idx, idx + 3] = -self.j_hop * phase
                    # Ensure Hermitian conjugacy for the backward hop
                    H[idx + 3, idx] = -self.j_hop * np.conjugate(phase)
                    
        return H.tocsr()

    def compute_ipr(self, eigenvectors: np.ndarray) -> np.ndarray:
        """Computes the Inverse Participation Ratio (IPR) to measure localization."""
        prob = np.abs(eigenvectors)**2
        cell_prob = np.sum(prob.reshape(self.n_sites, 3, -1), axis=1)
        return np.sum(cell_prob**2, axis=0)