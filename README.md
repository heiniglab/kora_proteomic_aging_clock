# KORA proteomic aging clock

This submission checkout contains the analyses for the December manuscript. The selected clock is NN_years_0, trained on S4, F4 and FF4 visits. The final supplementary workbook and approved figure files are separate submission artifacts. Generated analysis outputs are written to the local `outputs/` directory.

## Test the manuscript notebook with dummy data

Download the dummy data and preserve the directory structure of `proteomic_clock_dummy_data/survivor_cohort/`. [Dummy data on Google Drive](https://drive.google.com/drive/folders/1mUnzHv7LxCsYMA0EMnXk2cT7T3P1WqTN?usp=drive_link)

The notebook reads the supplied predictions and SHAP values, so this test starts after clock training. It uses Elastic Net as the main clock and the synthetic neural network as the Extended Data Fig. 3 comparator.

### 1. Set up Python

#### Linux (x86-64)

From the repository root, create and activate the Conda environment. It uses CPU PyTorch.

```sh
conda env create -f environment-linux.yml
conda activate kora-manuscript-cpu
```

On the project cluster, you can also use the existing environment with `conda activate neural_network_env`.

#### macOS

From the repository root, create a Python 3.11 environment. On Apple Silicon, use native ARM64 Python.

```sh
python3.11 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
```

On Apple Silicon, install these builds. [PyTorch 2.7.0 wheels](https://pypi.org/project/torch/2.7.0/)

```sh
python -m pip install "torch==2.7.0" "numpy==2.2.5"
```

On an Intel Mac, use the x86-64 wheel with NumPy 1.x. GSEApy 1.1.8 may need to build from source on Intel macOS. [PyTorch 2.2.2 wheels](https://pypi.org/project/torch/2.2.2/) · [GSEApy 1.1.8 distributions](https://pypi.org/project/gseapy/1.1.8/)

```sh
python -m pip install "torch==2.2.2" "numpy==1.26.4"
```

On either Mac, install the remaining packages in the same environment.

```sh
python -m pip install "pandas==2.2.3" "scipy==1.15.2" "scikit-learn==1.6.1" \
  "statsmodels==0.14.4" "lifelines==0.30.0" "matplotlib==3.10.1" "seaborn==0.13.2" \
  "plotly==6.0.1" "PyYAML==6.0.2" "openpyxl==3.1.5" "gseapy==1.1.8" \
  "pytorch-lightning==2.5.1.post0" "jupyterlab==4.4.10"
```

### 2. Point one symlink at the dummy input manifest

Run these commands from the repository root. Set `DUMMY_ROOT` to the location of your downloaded `survivor_cohort` folder. The copy step installs the included manifest template if the download does not already contain it.

```sh
DUMMY_ROOT="$HOME/Downloads/proteomic_clock_dummy_data/survivor_cohort"
cp -n notebooks/manuscript_inputs.dummy.yaml "$DUMMY_ROOT/manuscript_inputs.yaml"
mkdir -p links
ln -s "$DUMMY_ROOT/manuscript_inputs.yaml" links/manuscript_inputs.yaml
```

If `links/manuscript_inputs.yaml` already exists, repoint that link to the downloaded manifest. The notebook resolves all data paths relative to the manifest's actual location. This includes the compressed proteomics and SHAP files, the clinical and mortality data, the comparison clocks, and the reference files.

### 3. Run and check the notebook

```sh
python -m jupyterlab notebooks/manuscript_analysis.ipynb
```

Select the kernel for the environment above. To check the file exports, set `SAVE_RESULTS = True` in the first cell. Then choose **Restart Kernel and Run All Cells**. Near the start, expect `Input manifest: manuscript_inputs.yaml` and `11,347 visit predictions loaded`. A complete test reaches the Fig. 6c importance plot. All 35 cells ran in a fresh Linux environment created from `environment-linux.yml`, with CSV, PNG, and PDF exports enabled. With default paths, exports go to `outputs/manuscript_analysis/`. A full run on macOS is pending.

### What the dummy test contains

Participant IDs, visit measurements, outcomes, predictions, and SHAP values were generated from synthetic inputs. The design uses the manuscript-reported S4 sample size and age limits, panel size, and named protein labels and SHAP directions visible in the paper. The package also includes the Hallmark gene-set library, verified gene mappings for named proteins, and six original aggregate G-computation result rows. The MR workbook contains only simulated estimates. It selects the protein labels shown in the submitted Fig. 6c, with bar heights, rank order, and overlap calculated from the dummy SHAP values. Reference files label their sources. Dummy-run outputs test the analysis code and will differ from the manuscript results.

## Original manuscript analyses

The original cluster package versions are recorded in `neural_net.yaml`.

The original analyses require a quality-controlled KORA proteomics data matrix prepared in advance. Supply the log₂-transformed, feature-wise quantile-transformed and z-scaled matrix with participant IDs, examination waves, and chronological age fields. Set `dataset_path` in the manuscript input manifest for the notebook and the KORA `file_path` in `data/datasets_config.yaml` for clock training and wave transfer. The reviewer bundle includes a ready-to-use synthetic matrix for the notebook.

In a checkout without `links/manuscript_inputs.yaml`, the notebook uses `notebooks/manuscript_analysis.yaml`. Set up the controlled KORA input links and clock outputs listed in that manifest. For Fig. 4, supply the final aggregate G-computation CSV at the manifest's `mediation_csv` path.

Training launchers are under `scripts/slurm/`, and training configurations are under `users/sophie/`. The manuscript notebook exports individual tables and figures, including source numbers for the manually assembled Fig. 3b panel. The supplement workbook, literature annotations, and GWAS source descriptions are prepared separately. The notebook reads supplied MR estimates for the overlap analysis and Fig. 6c. The MR fits and regional plot in Fig. 6d are separate workflows.

The broad hyperparameter search used chronological age in days. The selected clock used chronological age in years.

### KORA wave transfer for Extended Data Fig. 2

The source clock was trained on S4 and FF4. The transfer applies its saved model to F4 within KORA. The source and target run directories are listed in `users/sophie/output_files_mapping.yaml`. With those runs and the controlled KORA inputs available, run `python -B scripts/transfer_to_kora_wave.py` from the repository root. Set `f4_transfer_predictions` in the manuscript input manifest to the resulting F4 `predictions.csv`. The output directory retains its historical name, `transfer_to_external_dataset`, so the archived predictions remain compatible with the manifest.

### S4 mortality g-computation for Fig. 4

The notebook cell before Fig. 4 reports the association of each of the seven baseline risk factors with S4 mortality in a separate Cox model adjusted for age and sex. It reports both nominal and Benjamini–Hochberg adjusted P values. The cell runs independently of the six-exposure mediation analysis.

`scripts/g_computation/survival_model.py` contains the final archived estimator. It fits the S4 baseline mediator model and the monthly pooled mortality model, then evaluates the natural course and the three intervention scenarios at 21 years. The indirect, direct, and total effects are the differences R11 − R10, R10 − R00, and R11 − R00, expressed in percentage points. The `settings.yaml` in the same directory records the six exposures, 10,000 simulated participants per scenario, 2,000 participant bootstrap draws per exposure, and the original seed. The archived run used the numerical package versions recorded in `neural_net.yaml` with `pygformula==1.1.8` added.

With the controlled inputs and selected clock predictions configured in the manuscript manifest, prepare a new run directory. To check the six cohort sizes and death counts against an archived aggregate result, add `--reference-results PATH` to the preparation command.

```sh
RUN=outputs/pygformula_s4_survival/submission_reproduction
python -B scripts/g_computation/prepare.py "$RUN" --inputs notebooks/manuscript_analysis.yaml
sbatch --wait --array=0-479%32 --output="$RUN/shards/slurm-%A_%a.log" scripts/g_computation/launch.sbatch "$RUN"
python -B "$RUN/bootstrap.py" collect
```

Submit the array with site-specific Slurm options where needed. Collect after all 480 tasks succeed. On a Linux system without Slurm, run `python -B "$RUN/bootstrap.py" task ID` for each ID printed by preparation, then collect. Each run directory holds restricted cohort inputs, software versions, input hashes, and resumable bootstrap checkpoints. Keep the directory local. Set `mediation_csv` in the manuscript input manifest to the final `all_results_final.csv` for Fig. 4 and its mediation table.

## 👥 Contributors

- **Raphael Lermer** – Owner & Scientist
- **Sophie Pusch** – Undergraduate
- **Dr. Matthias Heinig** – Principal Investigator (PI)
