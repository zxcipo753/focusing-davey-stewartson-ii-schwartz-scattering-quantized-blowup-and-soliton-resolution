# Focusing Davey–Stewartson II in the Schwartz class

Scattering, quantized blow-up and soliton resolution

Qian Peng and Peiwei Wu · January 1, 2027  
Correspondence — [Qian Peng](mailto:qianpeng@student.unimelb.edu.au)

Consolidates and extends our earlier partial results in doi:10.5281/zenodo.25706207 (v1.0.0: doi:10.5281/zenodo.25706208, P. Wu and Q. Peng, December 2026).

The [earlier work](https://doi.org/10.5281/zenodo.25706207) and its [December 2026 release](https://doi.org/10.5281/zenodo.25706208) treated the first mass threshold and regular scattering data. This monograph gives the arguments in full and extends them to singular profiles, prescribed lump counts and the fixed-width resolution question.

## Results and scope

The focusing equation is $i q_t + Dq + 2qD\Delta^{-1}(|q|^2)=0$ on the plane, with $D=\partial_x^2-\partial_y^2$. In this normalization the stationary lump $2/(1+|X|^2)$ has mass $4\pi$.

- Every Schwartz datum of mass at most $4\pi$ scatters. At each higher mass, two-sided scattering to one free state is relatively open and dense in the complex Schwartz mass sphere. The proof uses four real conditions from a quaternionic line against three real modulation parameters.
- The first zero of a regularized Fredholm determinant gives an exact test for finite-time blow-up. Each zero of spatial order $2m_a$ contributes an atom of mass $4\pi m_a$. A zero first reached at the infinite endpoint obstructs scattering.
- A simple zero gives a full-time lump profile. At higher orders a finite recursion extracts separated rational profiles along subsequences. The paper does not assert uniqueness of the limiting profile list.
- For every positive integer $n$ and mass above $4\pi n$, there are global solutions with $n$ incoming and $n$ outgoing traveling lumps, and other data with $n$ simultaneous finite-time blow-up points.
- A global example concentrates half a lump's mass on a disk of radius comparable to $1/|t|$ at both time infinities. This rules out universal resolution into free radiation and finitely many fixed-width traveling lumps.

Genericity here concerns the full complex Schwartz topology. It gives no probability statement or density conclusion within a symmetry class. The singularity test concerns maximal strong solutions and specifies no weak continuation beyond blow-up.

## Reading the manuscript

[main.tex](main.tex) contains the complete proofs and bibliography. Section 1 states the results. Sections 2–7 develop the Dirac bound, the mass constraint and inversion. Sections 8–14 give the determinant and maximal-flow criteria. Sections 15–19 derive the profiles and construct the examples. Sections 20–21 address compactness and radial data. The appendices contain independent calculations, the Gaussian sign computation and the normalization used by the verifier.

## Reproducing the finite checks

Use Python 3 with SymPy installed. From the repository root run

```sh
python3 verify.py
```

For an isolated run, install SymPy in the active virtual environment and use

```sh
OMP_NUM_THREADS=1 python3 -I -B -W error verify.py
```

The program reads no data files. It runs 75 core symbolic checks, nine checks of the conventions and reciprocal-time formulas, and independent polynomial and rational-arithmetic tests, including the Gaussian table in Appendix B. Any failure raises an exception. The program tests finite identities and constants. The analytic arguments for transversality, compactness, inversion and convergence require mathematical review.

## Citation and license

Use [CITATION.cff](CITATION.cff) for the authors and release information. This work is a separate release from the earlier deposit. The two DOI links above identify the earlier work only.

Repository slug — `focusing-davey-stewartson-ii-schwartz-scattering-quantized-blowup-and-soliton-resolution`

The manuscript source and verification program are distributed under the [MIT License](LICENSE).
