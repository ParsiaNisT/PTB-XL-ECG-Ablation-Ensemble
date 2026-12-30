# PTB-XL ECG architecture ablation and ensemble study

Research code accompanying **Do Architectural Additions Help? A Multi-Seed Ablation and Ensemble Study of 12-Lead ECG Classification on PTB-XL**, by Parsia Ranjbar, Department of Computer Engineering, Islamic Azad University, North Tehran Branch, Tehran, Iran.

## Files
- `notebooks/01_Original_Colab_Experiments.ipynb`: original experimental development notebook, including the pilot, full-dataset preprocessing, baseline models, training, ensemble and initial ablation. Outputs and runtime metadata were removed for release; cell sources are retained. The notebook is a historical record, not a clean one-click training workflow.
- `notebooks/02_MultiSeed_Recovery.ipynb`: matched-seed architecture recovery and continuation, including model definitions and training functions. Requires the original saved arrays and previous run directories; do not run all cells without reading the recovery checks.
- `evaluation/ECG_Final_Evaluation.py`: locked native test, checkpoint and data audit, patient-clustered bootstrap, class-level results.
- `evaluation/ECG_Final_Robustness_Latency.py`: original synthetic-noise and single-session T4 microbenchmark evaluation; includes the nine controlled corruption conditions.
- `analysis/verify_aggregate_results.py`: validation of aggregate exports (not a raw-signal or model re-evaluation).
- `analysis/plot_results.py`: regenerates the four numerical result figures from aggregate CSVs.

## Data and environment
PTB-XL version 1.0.3 is available at [PhysioNet](https://physionet.org/content/ptb-xl/1.0.3/) under CC BY 4.0. This source-code archive does not redistribute recordings, patient-level predictions, metadata files, model weights, or the manuscript's unpublished result tables. Use the 100 Hz recordings and original published folds; the historical notebooks document the project's original Drive directory layout. Exact re-evaluation additionally needs the original pilot metadata (for the exposure exclusion) and the checkpoint and preprocessed-array files referenced by the locked evaluation scripts. These are not included. Do not silently substitute different splits, weights, or noise settings and claim exact reproduction.

The training and inference code was designed for Colab using PyTorch and a Tesla T4 GPU. The reported stress test used PyTorch 2.14.1+cu130, CUDA 13.0, NumPy 2.4.6 and SciPy 1.16.3. See the notebook and script imports for other requirements. A matching environment and the complete original artifact tree are required to reproduce exact reported measurements; the dependency list is not a fully locked historical environment.

## Suggested workflow
1. Read the original notebook's full-dataset section and prepare the saved arrays and official fold split. Do not treat exploratory pilot metrics as final evaluation.
2. Fit the constituent models and the initial ablations; use the recovery notebook for the matched-seed extension with the expected files and checkpoints.
3. Review the final evaluation script's hash checks and expected directory layout. Run only on a copy of the experiment directory with the original prerequisites.
4. Run the robustness/latency script using the locked protocol. Its latency results are from a single fixed-order session; a randomized, repeated-session experiment is required to establish small speed differences.
5. Given the exported aggregate CSV/JSON tree, run:
   ```bash
   python analysis/verify_aggregate_results.py /path/to/aggregate_results
   python analysis/plot_results.py /path/to/aggregate_results /path/to/figures
   ```

This package preserves the available research code for transparency. It has not been re-executed end to end on raw ECGs in the release environment. No claim of clinical validation, external generalization, or exact independent reproducibility is made. Copyright and license terms for the source code must be confirmed by the author before applying an open-source license.
