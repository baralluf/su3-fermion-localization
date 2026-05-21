# SU(3) Fermion Localization Simulator

## Overview
This repository contains a Python-based computational model that simulates the localization and topological properties of SU(3) fermions in non-Abelian gauge fields. Originally developed using Mathematica, the core engine has been translated into Python to leverage industry-standard numerical computing libraries.

The primary goal of this project is to model complex quantum state behaviors, specifically focusing on Color-Orbit Coupling and Color-Flip Fields, while optimizing the computational overhead required for large-scale tight-binding Hamiltonian matrices.

## Computational Highlights
This project demonstrates several advanced numerical and software engineering techniques
 Sparse Matrix Optimization Utilizes `scipy.sparse` to efficiently construct and store large, high-dimensional Hamiltonian matrices, significantly reducing memory consumption.
 Efficient Eigensolvers Implements Arnoldi iteration methods (`scipy.sparse.linalg.eigsh`) to rapidly converge on the lowest eigenvalues and corresponding eigenvectors for massive systems.
 Statistical Metric Extraction Computes the Inverse Participation Ratio (IPR) to quantitatively measure the degree of wave-function localization across the lattice.
 Algorithm Translation Successfully refactored procedural academic scripts into modular, Object-Oriented Python code.

## Scientific Context
The underlying physics explores a 1D lattice system with internal SU(3) degrees of freedom. By manipulating the on-site potential energies, nearest-neighbor hopping parameters, and RF field coupling, the model identifies phase transitions between extended and localized states. 

## Project Structure
 `src` Contains the core Python source code, including the `LatticeModel` class and matrix generation logic.
 `notebooks` Includes Jupyter Notebooks used for exploratory data analysis, complex scaling plots, and phase diagram visualizations.

## Getting Started

### Prerequisites
Ensure you have Python 3.8+ installed. Install the required dependencies using
```bash
pip install -r requirements.txt