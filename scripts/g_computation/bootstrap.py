"""Run and collect participant bootstrap draws for S4 survival g-computation."""

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import pandas as pd

from survival_model import run_factor


RUN = Path(__file__).resolve().parent
EFFECTS = ("indirect", "direct", "total")


def read(name):
    return json.loads((RUN / name).read_text())


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def checkpoint(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, allow_nan=False) + "\n")
    temporary.replace(path)


def csv_output(name, rows):
    path = RUN / name
    temporary = path.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(temporary, index=False)
    temporary.replace(path)


@contextmanager
def locked(path):
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def context():
    hashes = read("run_files.json")
    for name, expected in hashes.items():
        if digest(RUN / name) != expected:
            raise ValueError(f"Run inputs or source changed: {name}")
    settings = read("settings.json")
    manifest = read("input_manifest.json")
    if settings["run_id"] != manifest["run_id"] or settings["run_id"] != RUN.name:
        raise ValueError("Mismatched run identifiers")
    return settings, manifest, digest(RUN / "run_files.json")


def validate(row, horizon):
    risks = ("R00", "R10", "R11", "natural_course_risk_horizon", "observed_risk_horizon")
    if row["followup_years"] != horizon or not all(0 <= row[key] <= 1 for key in risks):
        raise ValueError("Invalid horizon-specific risks")
    r00, r10, r11 = (row[key] for key in ("R00", "R10", "R11"))
    for name, effect in zip(EFFECTS, (100 * (r11 - r10), 100 * (r10 - r00), 100 * (r11 - r00))):
        if not math.isclose(row[name + "_pp"], effect, abs_tol=1e-10):
            raise ValueError(f"{name} is inconsistent with the risks at year {horizon}")


def run_task(task_id):
    settings, manifest, signature = context()
    factors = list(settings["exposures"])
    batch, factor_index = divmod(task_id, len(factors))
    size, requested = settings["batch_size"], settings["nsamples"]
    start = batch * size
    if task_id < 0 or start >= requested:
        raise ValueError("Invalid task ID")

    factor = factors[factor_index]
    cohort = manifest["cohorts"][factor]
    datafile = RUN / cohort["file"]
    if digest(datafile) != cohort["sha256"]:
        raise ValueError("Cohort digest mismatch")
    baseline = pd.read_pickle(datafile)
    path = RUN / "shards" / f"task_{task_id:03d}.json"
    identity = dict(run_id=settings["run_id"], signature=signature, task=task_id, risk_factor=factor)
    horizon, seed = settings["reporting_year"], settings["seed"]

    def fit(data, simulation_seed):
        result = run_factor(data, horizon, simulation_seed, settings["n_simul"])
        validate(result, horizon)
        return result

    with locked(path.with_suffix(".lock")):
        state = json.loads(path.read_text()) if path.exists() else dict(**identity, point=None, replicates=[])
        if any(state[key] != value for key, value in identity.items()):
            raise ValueError("Foreign checkpoint")

        draws = state["replicates"]
        stop = min(start + size, requested)
        if len(draws) > stop - start or [row["replicate"] for row in draws] != list(range(start, start + len(draws))):
            raise ValueError("Invalid saved replicate range")
        for row in draws:
            validate(row, horizon)

        if batch == 0:
            if state["point"] is None:
                print(f"Point estimate for {factor}", flush=True)
                state["point"] = fit(baseline, seed)
                checkpoint(path, state)
            validate(state["point"], horizon)

        for replicate in range(start + len(draws), stop):
            started = time.monotonic()
            rng = np.random.default_rng(np.random.SeedSequence([seed, factor_index, replicate]))
            picks = rng.integers(len(baseline), size=len(baseline))
            simulation_seed = int(rng.integers(1, 2**32 - 1))
            sample = baseline.iloc[picks].copy()
            sample["zz"] = np.arange(len(sample))
            row = fit(sample, simulation_seed)
            draws.append(dict(replicate=replicate, simulation_seed=simulation_seed,
                              seconds=time.monotonic() - started, **row))
            checkpoint(path, state)
            print(f"{factor}: saved replicate {replicate + 1}/{requested} at {horizon} years", flush=True)


def collect():
    settings, manifest, signature = context()
    factors = list(settings["exposures"])
    requested, size = settings["nsamples"], settings["batch_size"]
    horizon = settings["reporting_year"]
    points, diagnostics = [], []

    for factor_index, factor in enumerate(factors):
        draws = []
        point = None
        for batch, start in enumerate(range(0, requested, size)):
            task_id = batch * len(factors) + factor_index
            state = read(f"shards/task_{task_id:03d}.json")
            identity = (state["signature"], state["risk_factor"], state["task"], state["run_id"])
            if identity != (signature, factor, task_id, settings["run_id"]):
                raise ValueError(f"{factor}: mismatched checkpoint")
            if batch == 0:
                point = state["point"]
            elif state["point"] is not None:
                raise ValueError("Unexpected additional point estimate")
            if [row["replicate"] for row in state["replicates"]] != list(range(start, min(start + size, requested))):
                raise ValueError(f"{factor}: missing or duplicate replicates")
            draws.extend(state["replicates"])

        if point is None:
            raise ValueError(f"{factor}: missing point estimate")
        validate(point, horizon)
        for row in draws:
            validate(row, horizon)
            diagnostics.append(dict(run_id=settings["run_id"], risk_factor=factor, **row))
        cohort = manifest["cohorts"][factor]
        if (point["N_unique_subjects"], point["deaths_full_followup"]) != (cohort["participants"], cohort["deaths"]):
            raise ValueError("Incorrect point sample")
        result = dict(
            run_id=settings["run_id"],
            risk_factor=factor,
            **point,
            n_bootstrap_requested=requested,
            n_bootstrap_successful=len(draws),
            n_simul=settings["n_simul"],
            seed=settings["seed"],
            ci_method="Participant bootstrap, 2.5th and 97.5th percentiles (linear interpolation)",
        )
        result.update({key: cohort[key] for key in
                       ("reference_exposure", "comparison_exposure", "n_reference", "n_exposed", "exposure_sd")})
        for effect in EFFECTS:
            values = [row[effect + "_pp"] for row in draws]
            lower, upper = np.percentile(values, [2.5, 97.5])
            result[effect + "_ci_lower_pp"] = lower
            result[effect + "_ci_upper_pp"] = upper
            result[effect + "_bootstrap_se_pp"] = np.std(values, ddof=1)
        result["percent_mediated"] = 100 * point["indirect_pp"] / point["total_pp"] if point["total_pp"] else None
        points.append(result)

    csv_output("bootstrap_diagnostics.csv", diagnostics)
    csv_output("all_results_final.csv", points)
    print(f"Validated {len(points)} exposures and {len(diagnostics)} bootstrap records.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    commands.add_parser("task").add_argument("task_id", type=int)
    commands.add_parser("collect")
    arguments = parser.parse_args()
    if arguments.mode == "task":
        run_task(arguments.task_id)
    else:
        collect()
