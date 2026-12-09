# BF-RFPOpt: Brillouin-Folded Riesz-Kernel Spectrum Optimization on Non-Spectral Self-Similar Measures
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25004639.svg)](https://doi.org/10.5281/zenodo.25004639)
Official reproducible Python implementation and numerical benchmarks for the manuscript:  
**"Brillouin-Folded Riesz-Kernel Spectrum Optimization for Sparse Signal Recovery on Non-Spectral Self-Similar Measures"**  
**Author:** Magdoleen Mutseam Mudawi (Department of Mathematics, Sudan International University)

## Overview
Deterministic Fourier frequency design for compressed sensing on non-spectral or biased self-similar fractal measures faces three coupled obstructions: fractal Fourier transform zeros ($\hat{\mu}(\xi) = 0$) in wideband sampling, **central-lobe spectral collapse** ($\mu_{\text{coh}} \to 0.998$) in unconstrained D-optimal experimental design, and **Dirichlet grating-lobe aliasing** on rational Cantor shift lattices. This repository implements **BF-RFPOpt**, a two-stage deterministic frequency optimization framework built upon:

- **Brillouin Folding & Zero-Free Fundamental Envelope Theorem:** Exploits the exact $T_{\text{FBZ}}^{(n)} = b^n / g_{\mathcal{B}}$ periodicity of depth-$n$ rational IFS leaf phase manifolds to confine frequencies to the Fundamental Brillouin Zone $\mathcal{Z}_{\text{FBZ}}^{(n)}$, retaining the complete geometric phase torus while strictly bounding $|\hat{\mu}(b^{-n}\xi)|^2 \ge \delta_{\text{FBZ}} > 0$.
- **Exact $\mathcal{O}(nq)$ Tree Riesz-Product Frame-Potential Identity:** Reduces the $N \times N$ column frame potential $\|A^* A\|_F^2$ ($N = q^n$) to an $m \times m$ finite Riesz-product kernel sum computable in $\mathcal{O}(nq)$ operations per pair without instantiating $N \times N$ matrices.
- **Two-Stage Coordinate Exchange & Smooth Minimax Coherence Polish:** Combines $\mathcal{O}(nqmM)$ Wynn–Fedorov Riesz-potential exchange with L-BFGS Log-Sum-Exp minimax coherence refinement over the recursive integer fractal difference-lag set $\mathcal{L}_n$.

## Key Benchmark Highlights
- **Simultaneous High Mask Energy & Low Coherence ($N = 256, m = 64$):** Across middle-third Cantor ($\mu_{1/3,2}$), non-divisible four-branch ($\mu_{1/6,4}$), and biased non-frame Cantor ($p = [0.3, 0.7]$) regimes, BF-RFPOpt maintains $\min |\hat{\mu}|^2 \in [0.7049, 0.8695]$ (near-unit noise inflation $1.044$–$1.135$) while lowering mutual coherence to **$0.2375$–$0.3248$** ($29\%$–$34\%$ below random sampling).
- **30-Trial Paired Recovery Gain ($N = 256, m = 56, s = 20, \text{SNR} = 25\text{ dB}$):** Reduces mean relative $L^2(\mu)$ reconstruction error by **41.5%** over zero-avoiding random sampling (`0.39457` vs. `0.67425`, paired $95\%$ CI $[+0.08436, +0.47501]$) and by **60.7%** over wideband uniform random sampling (`1.00437`), in `0.908 s` offline design time.
- **Large-Scale $\mathcal{O}(nq)$ Scalability ($N = 1024$ & $N = 4096$):** Completes offline spectrum design at $N = 4096$ ($m = 340, s = 75$) in `5.68 s` without forming $4096 \times 4096$ Gram matrices, reducing reconstruction error by **27.8%** over zero-avoiding random sampling and **91.9%** over wideband uniform sampling.

## Repository Contents
- `bf-rfpopt.ipynb`: Complete reproducible Jupyter/Kaggle notebook generating all tables (`Table 1`–`Table 3`), paired $95\%$ confidence intervals, and 300-DPI figures.
- `paper2_brillouin_spectrum_and_recovery.png`: Fractal Fourier mask energy profile with zero-free Fundamental Brillouin Zone and 30-trial paired reconstruction error comparison.
- `paper2_sample_complexity_and_conditioning.png`: Sample-complexity phase transition curve ($m \in [40, 80]$) and true-support condition number $\kappa_2(\Phi_{S^*})$ comparison.
## Citation & Archival DOI
Archived permanently on Zenodo: https://doi.org/10.5281/zenodo.25004639
## Requirements
- Python 3.8+ (`numpy`, `scipy`, `pandas`, `matplotlib`)
