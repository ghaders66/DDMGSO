# D-DMGSO with LR4 refinement: three-dimensional critical slip surfaces in open-pit slopes

Code and data of the article

> Saadati, G., Mohebbi Najm Abad, J., Javankhoshdel, S., Mohebbi, M., Schneider-Muntau, B.
> *Search briefly, refine early: a deterministic memory-guided optimiser for 3D critical slip surfaces
> in open-pit slopes.* Submitted to Results in Engineering.

The global search uses D-DMGSO, a dendritic extension of the Deterministic Memory-Guided Sensing
Optimisation (DMGSO), in the eleven-parameter NURBS surface family of Ma et al. (2023). It is followed by
LR4, a coarse-to-fine refinement that adds displacement fields to the search surface. The factor of
safety (FS) of every surface is computed with Spencer's method in Rocscience Slide3 (version 3.0,
build 3.037).

## Contents

| Folder | Content |
|---|---|
| `ddmgso/` | Python package with the methods of the study |
| `scripts/` | search, refinement, response grids, bend study and screening; `collect_results.py` derives the processed results from the run logs |
| `analysis/` | tables and figures of the article and of the Supplementary Material |
| `data/` | processed results, response grids, screening cells, slip surfaces and ground grids (`data/README.md`) |
| `tests/` | determinism tests and comparison of code versions |

The run logs contain every proposed surface with its decision vector, outcome and FS (about 0.7 GB
unpacked). They are deposited as `evaluation_logs.zip` in the Zenodo record of this repository
(<https://doi.org/10.5281/zenodo.25716702>). Unpacked into the repository root, the archive creates the
folders `results/` and `slide3_batches/`.

## Methods and code

| Article | Code |
|---|---|
| Surface family NURBS-11 (Section 2.1) | `families.py`: `Nurbs11`; bounds in `problems.py` |
| DMGSO core: sensing, memory, fusion, step control, relocation | `core.py`: `dmgso_optimize` |
| D-DMGSO: branch tips, selection, pruning, regrowth | `dendrite.py`: `dendritic_dmgso` |
| Slope, joint-alignment and kinetic priors | `prior.py`, `joints.py`, `kinetic.py` |
| Search boundary sensing (SB3) | `core.py`, `dendrite.py` (option `sb_boundary`) |
| LR4 displacement fields and coarse-to-fine schedule | `families.py`: `NurbsMultiDisplace`; `methods.py`: `run_lr_coarse_fine` |
| Slope-targeted census of the whole pit | `targeted.py`; `methods.py`: `run_dendrite_census` |
| Geometric screening before Slide3 | `screening.py` |
| Evaluation accounting, cache, replay of interrupted runs | `evaluators.py` |
| Coupling with the Slide3 engine | `slide3/` |
| Particle swarm optimisation (reference method) | `methods.py`: `run_pso` |
| Bend of refined surfaces (Eq. 29) | `bend.py` |

## Requirements

Python 3.10 or newer with the packages in `requirements.txt`. The tables and figures need neither Slide3
nor the run logs. New runs need Windows, Slide3 and a valid licence; the engine is called as
`Slide3Compute.exe`, and its location can be set with the environment variable `SLIDE3_ENGINE`.

## Reproducing the tables and figures

```
pip install -r requirements.txt
python analysis/make_tables.py         # data/results/tables/
python analysis/figures_10_11.py       # outputs/figures/
python analysis/figures_12_13.py
python analysis/figures_14_15.py
python analysis/figure_16_S1_S2.py
python analysis/figures_17_18.py
python analysis/figures_19_20.py
python analysis/figure_21.py
python analysis/figures_S3_S4.py
```

The script names give the figure numbers of the article, the table files carry the table numbers
(Tables 11-16 and S3-S14). Figures 1-9 are schematic drawings and views of the two models and are not
produced by these scripts. The screening localisation in Table S11, the offline ranking test of the priors
and the classification of the slip-surface base in Section 4.4 require the Slide3 models and are not
recomputed here.

With the run logs in `results/`, the processed results are derived again with
`python scripts/collect_results.py`.

## Slide3 models

The model files are not part of this repository. Case Study A is the Example 4 model of Rocscience; Case
Study B is the model of Salvalaggio et al. (2026). Both are available from their owners. With a copy of a
model:

1. place it as `model_data/case_a/model.slide3m2` or `model_data/case_b/model.slide3m2`;
2. select the case: `set DDMGSO_CASE=ex4` (Case A) or `set DDMGSO_CASE=model1s` (Case B);
3. build the column index with ground elevation and materials: `python scripts/build_column_index.py`;
4. for Case B, extract the joint and strength data: `python scripts/extract_case_b_inputs.py`.

The joint cohesion of unit QQ in Case B is 0.18 MPa in the model file and zero in Table 3 of Salvalaggio
et al. (2026). The value of the model file is used.

## New runs

| Experiment | Command, with `DDMGSO_CASE` as indicated |
|---|---|
| Case A, study region, search with 300, 600 or 3000 evaluations | `ex4`: `python scripts/run_parallel.py 4 search nurbs11 600 0-19 dendrite_slope_sb3_core_exp` |
| Case A, ablations and PSO | `ex4`: methods `dendrite_slope_sb3_core`, `abl_no_sb3`, `abl_no_prior`, `pso20` |
| Case A, whole pit | `ex4`: `python scripts/run_parallel.py 4 search nurbs11full 3000 0-9 dendrite_census_tgt`, and `pso20` |
| Case B, five searches | `model1s`: methods `dendrite_jnt_sb3_core_exp`, `dendrite_slope_sb3_core_exp`, `dendrite_kin_sb3_core_exp`, `dendrite_kin2_sb3_core_exp`, `pso20` with 600 evaluations |
| LR4 refinement | `python scripts/run_parallel.py 4 refine data/run_inputs/<file>.json 1000 0-19` (`--full` for the whole pit) |
| Bend study, Case B | `model1s`: `python scripts/run_bend_study.py` |
| Response grids | `python scripts/run_fs_response_grid.py ex4` and `m1s` |
| Kinematic and kinetic screening, Case B | `model1s`: `python scripts/kinematic_screening.py`, `python scripts/kinetic_screening.py` |

The starting surfaces of the refinement runs in `data/run_inputs/` are written by
`scripts/select_starting_surfaces.py`. The correspondence between the names used in the article, the
study folders and the method names in the logs is given in `data/results/experiments.csv`.

## Evaluation accounting

Budgets are counted in charged Slide3 evaluations. Valid and rejected Slide3 evaluations cost one
evaluation each; surfaces removed by the geometric screening and repeated surfaces are free. All methods,
including PSO, use the same evaluation layer.

## Determinism

D-DMGSO, the census and LR4 use no random numbers: a run is defined by its configuration and its run
identifier, which selects a block of a low-discrepancy sequence. PSO uses a pseudo-random generator that
is initialised with the run identifier. `python tests/test_determinism.py` repeats runs on analytic
functions and compares the sequences of evaluated points. `tests/equivalence/run_case.py` compares two
versions of the code on an analytic slope with a substitute objective.

## Licence

Code: MIT licence (`LICENSE`). Data and run logs: Creative Commons Attribution 4.0 International
(`data/LICENSE`). Slide3 is a product of Rocscience Inc.

## Citation

Please cite the article and the archived version of this repository (`CITATION.cff`):

> Saadati, G., Mohebbi Najm Abad, J., Javankhoshdel, S., Mohebbi, M., Schneider-Muntau, B. (2026).
> D-DMGSO with LR4 refinement: code and data for three-dimensional critical slip surfaces in open-pit
> slopes (version 1.0.0). Zenodo. <https://doi.org/10.5281/zenodo.25716702>

## References

* Ma, T., Cami, B., Javankhoshdel, S., Corkum, B., Chan, K., Gandomi, A. H. (2023). Spline search for slip
  surfaces in 3D slopes. *International Journal of Geomechanics*, 23(8), 04023114.
* Saadati, G., Mohebbi Najm Abad, J., Javankhoshdel, S., Mohebbi, M., Schneider-Muntau, B. (2026). DMGSO: A
  deterministic memory-guided sensing framework for derivative-free optimization. SSRN 7741879.
* Salvalaggio, C., Baninajarian, L., Moallemi, S., Kamalibandpey, A., Javankhoshdel, S. (2026). A new search
  algorithm in 3D limit equilibrium method for slope stability analysis of soil and rock slopes. *Geodata
  and AI*, 9, 100093.
