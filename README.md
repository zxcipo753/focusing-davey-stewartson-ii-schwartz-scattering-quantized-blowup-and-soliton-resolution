# Focusing Davey–Stewartson II in the Schwartz class

Scattering, quantized blow-up and soliton resolution

Qian Peng and Peiwei Wu · January 1, 2027  
Correspondence — [Qian Peng](mailto:qianpeng@student.unimelb.edu.au)

In their [earlier work](https://doi.org/10.5281/zenodo.25706207) ([v1.0.0, December 28, 2026](https://doi.org/10.5281/zenodo.25706208)), Peiwei Wu and Qian Peng proved scattering below the first lump mass, classified the exceptions at equality and characterized divergence of the spacetime norm on the closed mass ball. This monograph includes the proofs and treats the maximal lifespan and generic scattering at arbitrary mass.

## Results and scope

The focusing equation is $i q_t + Dq + 2qD\Delta^{-1}(|q|^2)=0$ on the plane, with $D=\partial_x^2-\partial_y^2$. In this normalization the stationary lump $2/(1+|X|^2)$ has mass $4\pi$.

- Every Schwartz datum of mass at most $4\pi$ scatters. At each higher mass, two-sided scattering to one free state is relatively open and dense in the complex Schwartz mass sphere. The proof uses four real conditions from a quaternionic line against three real modulation parameters.
- The first zero of a regularized Fredholm determinant gives an exact test for finite-time blow-up. Each zero of spatial order $2m_a$ contributes an atom of mass $4\pi m_a$. A zero first reached at the infinite endpoint obstructs scattering.
- As regular slices approach the first singular slice, each simple zero gives one asymptotic lump in profile coordinates without passing to a subsequence. Its phase can vary with the slice. At higher orders the expansion into separated rational profiles holds along subsequences. The proof gives convergence in distance and leaves uniqueness of the limiting list undecided. The map $D_t$ takes the entire expansion to physical coordinates.
- For every positive integer $n$ and mass above $4\pi n$, there are global solutions with $n$ incoming and $n$ outgoing traveling lumps, and other data with $n$ simultaneous finite-time blow-up points.
- A global example concentrates half a lump's mass on a disk of radius comparable to $1/|t|$ at both time infinities. This rules out universal resolution into free radiation and finitely many fixed-width traveling lumps.

Genericity here concerns the full complex Schwartz topology. It gives no probability statement or density conclusion within a symmetry class. The singularity test concerns maximal strong solutions and specifies no weak continuation beyond blow-up.

## Reading the manuscript

[main.tex](main.tex) contains the complete proofs and bibliography. Section 1 states the results. Sections 2–7 develop the Dirac bound, compactness, transversality, and the scattering transform. Sections 8–14 give the Fredholm determinant, mass defect, inversion (Section 8), maximal-flow criteria, and the regular domain of inversion (Section 13). Sections 15–19 derive the profiles and construct the examples. Sections 20–21 address compactness and radial data. The appendices contain independent calculations, the Gaussian sign computation and the normalization used by the verifier.

## Reproducing the finite checks

Use Python 3 with SymPy installed. From the repository root run

```sh
python3 verify.py
```

The isolated run was tested with CPython 3.9.6, SymPy 1.14.0 and mpmath 1.3.0. The `-I` flag excludes packages installed only in the user site. To reproduce this combination with a Python 3.9.6 interpreter, run

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install sympy==1.14.0 mpmath==1.3.0
OMP_NUM_THREADS=1 python3 -I -B -W error verify.py
```

The program reads no data files. It runs 75 core symbolic checks, nine checks of the conventions and reciprocal-time formulas, and independent polynomial and rational-arithmetic tests, including the Gaussian table in Appendix B. It checks the count for every group and all 528 iterations of the split and phase tests. Any failure raises an exception. The program tests finite identities and constants. The analytic arguments for transversality, compactness, inversion and convergence require mathematical review.

## Citation and license

Use [CITATION.cff](CITATION.cff) for the authors and release information. This work is a separate release from the earlier deposit. The two DOI links above identify the earlier work only.

Repository slug — `focusing-davey-stewartson-ii-schwartz-scattering-quantized-blowup-and-soliton-resolution`

The manuscript (`main.tex` and `main.pdf`) is licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/), and the verification program (`verify.py`) is distributed under the [MIT License](LICENSE).

## Author contributions and use of AI

Qian Peng and Peiwei Wu conceived the research program, shaped the mathematical framework and proof strategy, reviewed and revised the manuscript, and take responsibility for the content of the paper. AI assistants (Antigravity and Codex) contributed to proof exploration, verification scripting, and manuscript drafting.
