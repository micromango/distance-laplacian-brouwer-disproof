# Disproof and Asymptotic Analysis of a Distance Laplacian Analog of Brouwer's Conjecture

> **Preprint (Zenodo Version v3):** [https://doi.org/10.5281/zenodo.24684122](https://doi.org/10.5281/zenodo.24684122)  
> **Concept DOI (latest version):** [https://doi.org/10.5281/zenodo.24625514](https://doi.org/10.5281/zenodo.24625514)

## Files
- `main.tex`: Complete self-contained LaTeX manuscript (compatible with Overleaf, arXiv, Editorial Manager, and Tectonic). Note: uses the official Springer Nature `sn-jnl.cls` template, which is not redistributed in this repository; download it from [Springer Nature LaTeX Author Support](https://www.springernature.com/gp/authors/campaigns/latex-author-support) to recompile locally.
- `distance_laplacian_brouwer_disproof.pdf`: Compiled standalone vector PDF of the manuscript preprint (`main.tex`).
- `references.bib`: BibTeX bibliography matching the inlined `thebibliography` in `main.tex`.
- `verify_results.py`: Self-contained Python verification script reproducing:
  1. Tree Spectral Sandwich Theorem on all 200 trees ($2 \le n \le 10$);
  2. Exact equality cases $(P_3, 1)$, $(C_4, 2)$ and exact rational zero-sum subspace counterexamples on diameter-6 uniform caterpillars refuting Theorem 3.2 of Alali et al. (2026);
  3. The Rayleigh-quotient certificate at $r=n-2$ on paths ($4 \le n \le 100$), the factorization of the cubic excess coefficient, and finite-order numerical checks of the two path limits.
  4. Closed-form formulas and algebraic identities for symmetric spiders $S(k, L)$;
  5. Exhaustive censuses with $88/995$ connected graphs ($2 \le n \le 7$) and $1{,}572/2{,}285$ trees ($4 \le n \le 13$) violating the inequality. The script maximizes the excess and the ratio separately over $1 \le r \le n$ for each graph, then checks that $P_n$ uniquely maximizes both quantities at each tested order $n \ge 4$ in each census. It also verifies the fixed-rank comparison between $K_{1,9}$ and $P_{10}$.
  6. Extended adversarial experiments testing Conjectures 5.1 and 5.2 up to $n = 200$.
- `LICENSE`: MIT License for the verification script.

## Quick Verification
Use Python 3.9 or later with NumPy and NetworkX 3.2 or later.

```bash
python -m pip install numpy "networkx>=3.2"
python verify_results.py
```

## Citation
```bibtex
@misc{Zhang2026DistanceLaplacianBrouwer,
  author    = {Zhang, Ruixuan},
  title     = {Disproof and Asymptotic Analysis of a Distance Laplacian Analog of Brouwer's Conjecture},
  year      = {2026},
  version   = {v3},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24684122},
  url       = {https://doi.org/10.5281/zenodo.24684122}
}
```

## License
- The verification script (`verify_results.py`) is licensed under the [MIT License](LICENSE).
- The manuscript preprint (`main.tex` and `distance_laplacian_brouwer_disproof.pdf`) is shared under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), matching the Zenodo deposit.
