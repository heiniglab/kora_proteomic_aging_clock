"""Freeze the six S4 cohorts and source files in a new g-computation run directory."""

import argparse
from contextlib import redirect_stdout
from importlib.metadata import version
import os
from pathlib import Path
import shutil
import sys

import yaml


SOURCE = Path(__file__).resolve().parent
ROOT = SOURCE.parents[1]
MODEL_CONFIG = ROOT / "users/raphael/config.yaml"
DATASET_CONFIG = ROOT / "data/datasets_config.yaml"


def prepare(run, inputs, reference_results):
    run.mkdir(mode=0o700, parents=True, exist_ok=False)
    for folder in ("inputs", "shards", "runtime"):
        (run / folder).mkdir()
    for variable in ("XDG_CACHE_HOME", "MPLCONFIGDIR", "TMPDIR"):
        os.environ[variable] = str(run / "runtime")

    import pandas as pd
    from bootstrap import checkpoint, digest
    from survival_model import landmark_rows

    sys.path.insert(0, str(ROOT / "scripts"))
    from datamodule import ProteoDataModule
    from g_computation_inputs import validate_input_data

    inputs = inputs.resolve(strict=True)
    source_config = yaml.safe_load(inputs.read_text())
    dataset_path = inputs.parent / source_config["dataset_path"]
    predictions_path = inputs.parent / source_config["resage_path"]
    followup_path = inputs.parent / source_config["followup_csv"]

    # Keep the archived data-module settings and substitute the manifest's data paths.
    config = yaml.safe_load(MODEL_CONFIG.read_text())
    datasets = yaml.safe_load(DATASET_CONFIG.read_text())
    datasets[config["dataset_name"]]["file_path"] = str(dataset_path)
    dataset_snapshot = run / "datasets_config.yaml"
    dataset_snapshot.write_text(yaml.safe_dump(datasets))
    config.update(
        datasets_config_file=str(dataset_snapshot),
        data_path=str(dataset_path),
        resage_path=str(predictions_path),
        prediction_column_mapping=source_config["prediction_column_mapping"],
        num_workers=source_config.get("num_workers", 0),
    )
    model_snapshot = run / "model_config.yaml"
    model_snapshot.write_text(yaml.safe_dump(config))

    # The original data module can print intermediate rows. Keep those out of the run log.
    with open(os.devnull, "w") as quiet, redirect_stdout(quiet):
        module = ProteoDataModule(config, 10, 0)
        predictions = module.df_newresage.copy()
        module.prepare_data()
        module.setup()
        followup = pd.read_csv(followup_path, sep=";", index_col=0)
        module.create_table_describing_cohort(predictions, followup, variables=[])
        survival_data = module.surv_surv.copy()

    settings_file = SOURCE / "settings.yaml"
    settings = yaml.safe_load(settings_file.read_text())
    settings["run_id"] = run.name
    validate_input_data(survival_data, settings["exposures"])
    original = pd.read_csv(reference_results).set_index("risk_factor") if reference_results else None

    cohorts = {}
    for index, (factor, kind) in enumerate(settings["exposures"].items()):
        cohort = landmark_rows(survival_data, factor, kind)
        participants = len(cohort)
        deaths = int(cohort["event"].sum())
        if original is not None:
            reported = original.loc[factor]
            if (participants, deaths) != (reported["N_unique_subjects"], reported["deaths_full_followup"]):
                raise ValueError(f"{factor}: eligibility differs from the reference run")
        destination = Path("inputs") / f"factor_{index}.pkl"
        cohort.to_pickle(run / destination)
        (run / destination).chmod(0o600)
        exposure = cohort[factor]
        mean, sd = float(exposure.mean()), float(exposure.std())
        continuous = kind == "continuous"
        cohorts[factor] = dict(
            file=str(destination),
            sha256=digest(run / destination),
            participants=participants,
            deaths=deaths,
            exposure_mean=mean,
            exposure_sd=sd,
            reference_exposure=mean if continuous else 0,
            comparison_exposure=mean + sd if continuous else 1,
            n_reference=None if continuous else int(exposure.eq(0).sum()),
            n_exposed=None if continuous else int(exposure.eq(1).sum()),
        )
        print(f"{factor}: {participants} participants, {deaths} deaths", flush=True)

    for name in ("bootstrap.py", "survival_model.py"):
        shutil.copyfile(SOURCE / name, run / name)
    sources = {
        "input_manifest": inputs,
        "proteomics": dataset_path,
        "predictions": predictions_path,
        "mortality": followup_path,
        "model_config": MODEL_CONFIG,
        "dataset_config": DATASET_CONFIG,
        "prepare": Path(__file__).resolve(),
        "settings": settings_file,
        "data_module": ROOT / "scripts/datamodule.py",
        "validation": ROOT / "scripts/g_computation_inputs.py",
    }
    if reference_results is not None:
        sources["reference_aggregate"] = reference_results
    manifest = dict(
        run_id=run.name,
        cohorts=cohorts,
        source_sha256={name: digest(path) for name, path in sources.items()},
        versions={name: version(name) for name in ("pygformula", "numpy", "pandas", "statsmodels", "lifelines", "scipy")},
        python=sys.version,
    )
    checkpoint(run / "settings.json", settings)
    checkpoint(run / "input_manifest.json", manifest)
    frozen = (
        "settings.json", "input_manifest.json", "datasets_config.yaml", "model_config.yaml",
        "bootstrap.py", "survival_model.py",
    )
    checkpoint(run / "run_files.json", {name: digest(run / name) for name in frozen})

    batches = (settings["nsamples"] + settings["batch_size"] - 1) // settings["batch_size"]
    print(f"Prepared {run}. Bootstrap task IDs: 0–{batches * len(cohorts) - 1}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="A new local output directory")
    parser.add_argument("--inputs", type=Path, default=ROOT / "notebooks/manuscript_analysis.yaml",
                        help="Manuscript input manifest for the selected clock")
    parser.add_argument("--reference-results", type=Path,
                        help="Optional archived aggregate CSV for checking the six cohort sizes and death counts")
    arguments = parser.parse_args()
    prepare(arguments.run_dir.resolve(), arguments.inputs, arguments.reference_results)
