# WASP-36 b transit timing, 2010–2026

Code and data for the research note *"Fifteen Years of Transit Times Show No Period Change for WASP-36 b"* (S. Jeon).

We measured 62 mid-transit times of the hot Jupiter WASP-36 b from TESS 2-minute photometry (Sectors 8, 34, 61, 88 and 99; 2019–2026) and combined them with 20 published ground-based times (2010–2017). A constant period fits all 82 epochs. The fitted rate of period change is −1.2 ± 2.2 ms yr⁻¹ (95% limit Ṗ > −4.8 ms yr⁻¹), which gives a modified stellar tidal quality factor Q′★ > 7.7 × 10⁴.

**Updated ephemeris** (BJD_TDB; uncertainties scaled by √χ²ᵣ):

```
T_c(E) = 2457466.946986(50) + 1.537365558(51) × E
```

## Contents

| Path | What it is |
|---|---|
| `data/tess_times.csv` | 62 TESS mid-transit times measured here |
| `data/ground_epochs.csv` | 20 independent ground-based epochs used, with source bibcodes |
| `data/w36_all_epochs.csv` | All 82 epochs with O − C from the linear ephemeris (made by script 03) |
| `code/01_tess_timing.py` | Downloads the TESS light curves and measures each transit time |
| `code/02_limb_darkening_check.py` | Re-measures the times with free limb darkening (robustness check) |
| `code/03_ephemeris_analysis.py` | Linear vs quadratic ephemeris, BIC, period-change limit, Q′★, robustness checks |
| `code/04_oc_figure.py` | Draws the O − C figure |
| `figures/w36_oc.png` | Figure 1 of the note |

## Data columns

**`tess_times.csv`** (header line starts with `#`): `epoch` (orbits from 2455569.83771), `tc_bjd_tdb` (mid-transit time, BJD_TDB), `err_d` (1σ uncertainty, days, including the reduced-χ² and red-noise β scaling), `sector`, `npts` (points in the fitting window), `redchi2`, `beta`.

**`ground_epochs.csv`**: `E` (orbits from the first TESS transit, 2458518.505231), `tc` (BJD_TDB), `err` (days), `ref` (ADS bibcode of the source), `n_lc` (light curves combined; simultaneous multi-band GROND light curves were combined into a weighted mean, keeping the smallest single-band uncertainty).

**`w36_all_epochs.csv`**: `E`, `tc`, `err`, `src` (`TESS` or `literature`), `oc_lin_min` (O − C from the linear fit, minutes).

## Reproducing the results

Python 3 with `numpy`, `scipy`, `pandas`, `matplotlib`; script 01 also needs `lightkurve` and internet access to MAST.

```bash
pip install numpy scipy pandas matplotlib lightkurve
python code/01_tess_timing.py        # writes output/tess_times.csv (copy of data/tess_times.csv)
python code/02_limb_darkening_check.py
python code/03_ephemeris_analysis.py # prints every number quoted in the note
python code/04_oc_figure.py
```

Scripts 03 and 04 run from the repository root on the included data in about a second.

## Sources of the ground-based times

Times were taken from the compilation of Ivshina & Winn (2022, ApJS 259, 62), which draws on Smith et al. (2012), Maciejewski et al. (2016), Turner et al. (2016), Mancini et al. (2016) and Wang et al. (2021). Where several values exist for one transit, the original paper's value was used. Fifteen of the twenty were checked against the tables of the original papers.

## Acknowledgments

This work uses data from the TESS mission, funded by the NASA Science Mission Directorate, obtained from the Mikulski Archive for Space Telescopes (MAST). The author used Claude (Anthropic), an AI assistant, to help write the analysis code; the author checked the results and is responsible for the content.

## License

Code: MIT License (see `LICENSE`). Data and figure: CC BY 4.0.
