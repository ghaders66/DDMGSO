# Data

All factors of safety (FS) are Spencer values computed with Rocscience Slide3 (version 3.0, build 3.037),
except the analytical FS in `screening/`. Case A is the Example 4 model of Rocscience, Case B the model of
Salvalaggio et al. (2026). Coordinates are model coordinates in metres.

Reference results of the Intelligent Search (IS) of Slide3: 1.0310 in the study region of Case A and
1.0033, 1.159 and 1.197 for the northern, central and eastern mechanisms of the whole pit (12 976 evaluated
surfaces); 1.3379 in Case B, recomputed in the supplied model (published value 1.34; 12 980 surfaces).

## results/

| File | Content |
|---|---|
| `experiments.csv` | the 31 experiments: case, configuration name of the article, stage, start configuration of the refinement, study folder and method name in the run logs, number of runs, budget |
| `per_run_FS.csv` | the 510 runs: final FS, budget, charged evaluations, valid and rejected Slide3 evaluations, surfaces removed by the screening, cache hits, proposals, Slide3 batches |
| `best_so_far_traces.csv` | best FS found so far. Only the evaluations at which the value improves are stored; between them the value is constant. `evaluation` counts the charged evaluations of the stage from 1. For refinements, the surface of the search is the start and evaluation 1 repeats it |
| `caseA_whole_pit_footprint.csv` | plan centroid and FS of every surface with a valid FS in runs 0-2 of the census and of PSO on the whole pit (3000 evaluations per run) |
| `bend_sensitivity.csv` | refinement of five Case B surfaces with bend limits of 25, 35 and 50 degrees and without limit |
| `FS_response_grid_caseA.csv`, `FS_response_grid_caseB.csv` | 21 x 21 Slide3 analyses around the best refined surface: depth below ground multiplied by 0.6-1.4, surface shifted by up to 150 m along strike |
| `FS_response_grid_caseA_codes.csv`, `..._caseB_codes.csv` | number of nodes per Slide3 result; negative values are Slide3 error codes |
| `tables/` | result tables of the article (11-16) and of the Supplementary Material (S3-S14), written by `analysis/make_tables.py` |

Run identifiers are 0-19 (study region of Case A, Case B) and 0-9 (whole pit). D-DMGSO configurations with
the same run identifier use the same part of the low-discrepancy sequence. PSO runs with the same
identifier are independent of them.

`caseA_whole_pit_footprint.csv`: columns `method` (`census`, `pso`), `run_id`, `evaluation`, `centroid_x_m`,
`centroid_y_m`, `FS_Spencer`.

`table_12a` and `table_12b` are the two parts of Table 12. `unpaired_comparisons_with_PSO.csv` contains the
Vargha-Delaney effect sizes quoted in the article, `response_grid_summary.csv` the roughness of the response
grids (Section 4.7).

## screening/

`caseB_kinetic_screening.csv`: planar and wedge mechanisms of the 904 face cells of Case B at the mechanism
scales R = 50, 100 and 200 m (1286 records per scale), with columns `x_m`, `y_m`, `kinetic_FS`, `mechanism`,
`scale_R_m`. The analytical FS ranks the cells and is not a Spencer FS.

## run_inputs/

Starting surfaces of the refinement runs: `{run: {"fs": FS after the search, "u": normalised vector of the
eleven NURBS parameters}}`. `base_best5_m1s.json` contains the five surfaces of the bend study.

| File name part | Search |
|---|---|
| `core_exp` | D-DMGSO, study region of Case A |
| `pso` | PSO |
| `tgt_full` | census, whole pit |
| `jnt`, `slope`, `kin`, `kin2` with `m1s` | joint, slope, kinetic I and kinetic II prior, Case B |

The number after `B` is the search budget.

## surfaces/

Triangulated slip surfaces in OBJ format: the three critical surfaces of the IS in Case A, the surface of
run 2 in the study region of Case A before and after LR4, the best surface of the whole pit after LR4, and
the five refined surfaces of the bend study of Case B without bend limit. The first line of each file gives
the configuration and the FS.

## model_derived/

`terrain_grids.npz`: ground elevation of Case A (whole pit and study region) and of Case B, sampled from the
Slide3 models for the figures, and the material index at the ground of Case B.

## Run logs (`evaluation_logs.zip`)

`results/<study folder>/runs/<method>_seed<run>.jsonl` contains one JSON record per proposed surface:

| Field | Content |
|---|---|
| `call` | index of the charged evaluation; 0 for proposals without a Slide3 evaluation |
| `kind` | `solver` (valid FS), `solver_rejected` (Slide3 error), `geometry_rejected` (removed by the screening), `cache` (repeated surface) |
| `u` | normalised decision vector |
| `fs` | Spencer FS or null |
| `digest` | content hash of the triangulated surface |
| `batch` | index of the Slide3 batch |

`results/<study folder>/study.json` summarises the runs. `results/fs_landscape_*` and
`slide3_batches/fs_landscape_*` contain the response grids with the Slide3 result of every node (`ex4`: Case
A, `m1s`: Case B).

## Checksums

`SHA256SUMS.txt` lists the SHA-256 value of every file in this folder; check with `sha256sum -c SHA256SUMS.txt`.

## Licence

Creative Commons Attribution 4.0 International, see `LICENSE`.
