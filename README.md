# Preprocessing Reliability Across Distributed Acoustic Sensing Applications: A Multi-Dataset Benchmark

Code and results for the paper of the same title.

## Contents

| Folder | What it holds |
|---|---|
| `code/das_bench/` | The shared package: configuration, data reading, segmentation and window cache, preprocessing, representations, splits, models, metrics, statistics, robustness, signal preservation, efficiency, plotting and the experiment runner. |
| `code/00_*.ipynb` to `code/15_*.ipynb` | One notebook per experiment (Experiments 0–10), plus setup, the paper's tables and figures (13) and the results audit (14, 15). |
| `code/revision1/` | Scripts added in the revision: the corrected ingest of the Brno and fin-whale data, the rerun, the three-seed confirmatory comparison and the error analysis. |
| `results/` | The results reported in the paper (see the last section). |

## Requirements

Python 3.10 with PyTorch 2.5.1 (CUDA 12.1), NumPy 1.26, SciPy 1.15, scikit-learn 1.7, PyWavelets 1.8 and pandas 2.3, plus matplotlib, h5py, statsmodels, psutil, tqdm and Pillow. `revision1/r1_rerun_notebooks.py` also needs nbformat and nbclient. XGBoost is optional: without it, the tree model uses scikit-learn's `HistGradientBoostingClassifier`.

The complete benchmark took about 110 h on one workstation with an 8 GB NVIDIA T1000 GPU.

## Data

The six datasets are public and available from their original providers, cited in the paper. Put them in one folder, one subfolder per dataset, named exactly as below (the names are set in `das_bench/config.py`):

| Dataset | Subfolder |
|---|---|
| Utah FORGE microseismic | `1. (Microseismic)_Utah_2024` |
| DAS-10 environmental sound | `2. (Enviromental_Sound)_DAS_10_2026` |
| Brno perimeter security | `3. (Perimeter_Security)_Brno_2024` |
| Xiamen railway | `4. (Railways)_Xiamen_2025` |
| Brienz rock slope | `5. (Rock_Slope_Failures)_Brienz_2023` |
| Fin whale | `6. (Marine_bioacoustics)_Fin_Whale_2025` |

`results/<dataset>/exp0_exploration/inventory.csv` lists every raw file the benchmark read, with its path relative to the project folder.

## Running

The code reads two environment variables:

- `DAS_BENCH_DATASETS`: the data folder above;
- `DAS_BENCH_RESULTS`: the folder that results are written to.

Without them it uses `code/Datasets` and `code/Results`. Setting `DAS_BENCH_SMOKE=1` runs the whole chain on a small subset as a quick test.

Run the notebooks from `code/` in this order: 00 to 12, then 14, 15 and 13. Notebook 02 builds the window cache (about 8 GB), on which the later notebooks train. Every sweep is resumable: results are appended to CSV files keyed by a hash of the run configuration, and finished runs are skipped.

## Reproducing the paper's results

The paper's Brno and fin-whale results use a corrected ingest: each channel's mean is removed before decimation, and each window is read with 1 s margins, so that the edge transient of the anti-aliasing filter falls outside it. The correction is in `revision1/r1_ingest_fix.py`; the other four datasets use the caches of notebook 02. From `code/`, with `DAS_BENCH_DATASETS` set:

1. With `DAS_BENCH_RESULTS` set to `../Results`, run notebooks 00, 01 and 02.
2. Copy `../Results` to `../Results_rev1`, then rebuild the Brno and fin-whale caches there:

   ```
   python -u revision1/r1_ingest_fix.py rebuild check --margin 1.0 --out ../Results_rev1 --report ../ingest_report
   ```

3. Run the experiments on the corrected caches, then redraw the figures and tables that come from notebooks 01 and 02:

   ```
   python -u revision1/r1_rerun_notebooks.py --root ../Results_rev1 03 04 05 06 07 08 09 10 11 12 14 15 13
   python -u revision1/r1_rerun_figures.py --root ../Results_rev1
   ```

4. With `DAS_BENCH_RESULTS` set to `../Results_rev1`, run the three-seed confirmatory comparison and the error analysis:

   ```
   python -u revision1/r1_train_and_save_predictions.py
   python -u revision1/r1_confirmatory_bootstrap.py
   python -u revision1/r1_error_analysis.py
   ```

`r1_rerun_notebooks.py` and `r1_rerun_figures.py` accept only a results folder named `Results_rev1`. The other scripts in `revision1/` were used during the revision:

- `r1_rerun_purge.py`, `r1_rerun_checkpoint.py`, `r1_rerun_compare.py` and `r1_rerun_figure_pairs.py` clear stale results and compare the rerun with the earlier results;
- `build_fig01_540.py` corrects the run count printed in the Figure 5 workflow diagram, a drawn figure that the code does not generate.

## Results

`results/` has the layout that the code writes to `DAS_BENCH_RESULTS`:

- `<dataset>/` (`Utah_2024`, `DAS_10`, `Brno`, `Xiamen`, `Brienz`, `Fin_Whale`): one folder of CSV tables per experiment (`exp0_exploration` to `exp10_efficiency`), the figures, and the window manifest and metadata of the cache (`cache/manifest.csv`, `cache/meta.json`);
- `_cross_dataset/`: tables and figures that combine the six datasets;
- `_paper/`: the tables and figures assembled for the paper (their file numbers follow the code, not the paper), and `split_manifests/` with the split of every dataset, protocol and ratio;
- `_revision1/`: the per-window test probabilities of the three-seed runs (`predictions/`), the confirmatory statistics and the error analysis;
- `_audit/`: the results audit;
- `_global/`: the configuration and software environment of the run.

The window caches themselves (`cache/windows.npy`, about 8 GB) are not included; steps 1 and 2 above rebuild them. Paths inside the result files are relative to the project folder.
