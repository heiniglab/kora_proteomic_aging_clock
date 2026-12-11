"""Original S4 survival estimator, extracted unchanged from the November production driver."""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from lifelines import KaplanMeierFitter
from pygformula import ParametricGformula
from pygformula.interventions import static

DAYS_PER_YEAR = 365.25
MONTHS_PER_YEAR = 12


def fit_baseline_mediator(covmodel, covname, fit_data):
    # The package passes repeated rows. Fit only once per participant.
    baseline = fit_data.loc[fit_data["t"].eq(1)]
    fit = smf.ols(f"{covname} ~ rf_mediator + age_c + age_c2", baseline).fit()
    return fit, float(np.sqrt(np.mean(fit.resid**2)))


def predict_baseline_mediator(covmodel, new_df, fit):
    model, residual_sd = fit
    return np.random.normal(model.predict(new_df), residual_sd)


def carry_mediator_forward(new_df, pool, time_name, t):
    return pool.loc[pool[time_name].eq(t - 1), "aa"].to_numpy()


def landmark_rows(data, factor, kind):
    columns = ["zz", "Chron. Age", "res_age", factor, "time_to_event", "event"]
    baseline = data.loc[data["Timepoint"].eq(1), columns].dropna().copy()
    if baseline.empty or baseline["zz"].duplicated().any():
        raise ValueError(f"{factor}: expected one S4 row per participant")
    if not np.isfinite(baseline[columns[1:]].to_numpy(dtype=float)).all():
        raise ValueError(f"{factor}: nonfinite measurements")
    if (baseline["time_to_event"] <= 0).any() or not baseline["event"].isin([0, 1]).all():
        raise ValueError(f"{factor}: invalid mortality follow-up")
    exposure = baseline[factor].astype(float)
    if kind == "continuous":
        if exposure.std() <= 0 or not np.isfinite(exposure.std()):
            raise ValueError(f"{factor}: no usable exposure variation")
        exposure = (exposure - exposure.mean()) / exposure.std()
    elif kind != "binary" or set(exposure) != {0, 1}:
        raise ValueError(f"{factor}: expected both binary levels")
    baseline["rf_mediator"] = exposure
    baseline["rf_outcome"] = exposure
    baseline["age_c"] = baseline["Chron. Age"] - baseline["Chron. Age"].mean()
    baseline["age_c2"] = baseline["age_c"] ** 2
    baseline["aa"] = baseline["res_age"]
    return baseline


def person_period(baseline):
    # At t=0 there is no mortality hazard. A death counts in its event month.
    # For censoring, only fully observed months contribute a non-event.
    months = baseline["time_to_event"].to_numpy() * MONTHS_PER_YEAR / DAYS_PER_YEAR
    events = baseline["event"].to_numpy(dtype=bool)
    last = np.where(events, np.ceil(months), np.floor(months)).astype(int)
    counts = last + 1
    rows = baseline[["zz", "aa", "rf_mediator", "rf_outcome", "age_c", "age_c2"]]
    obs = rows.iloc[np.repeat(np.arange(len(rows)), counts)].reset_index(drop=True)
    obs["t"] = np.arange(len(obs)) - np.repeat(np.cumsum(counts) - counts, counts)
    obs["death"] = (np.repeat(events, counts) & obs["t"].eq(np.repeat(last, counts))).astype(int)
    return obs


def run_factor(baseline, horizon, seed, n_simul):
    obs = person_period(baseline)
    time_points = int(obs["t"].max()) + 1
    zeros, ones = np.zeros(time_points), np.ones(time_points)
    model = ParametricGformula(
        obs_data=obs, id="zz", time_name="t",
        covnames=["rf_mediator", "rf_outcome", "aa"],
        covtypes=["normal", "normal", "custom"],
        covmodels=["NA", "NA", "aa ~ rf_mediator + age_c + age_c2 + t"],
        covfits_custom=[None, None, fit_baseline_mediator],
        covpredict_custom=[None, None, predict_baseline_mediator],
        basecovs=["age_c", "age_c2"],
        restrictions=[["aa", {"t": lambda t: t == 1}, carry_mediator_forward]],
        yrestrictions=[[{"t": lambda t: t >= 1}, 0]],
        outcome_name="death",
        ymodel="death ~ aa + rf_outcome + age_c + age_c2 + t",
        outcome_type="survival", time_points=time_points,
        int_descript=["R00", "R10", "R11"],
        Intervention1_rf_mediator=[static, zeros],
        Intervention1_rf_outcome=[static, zeros],
        Intervention2_rf_mediator=[static, zeros],
        Intervention2_rf_outcome=[static, ones],
        Intervention3_rf_mediator=[static, ones],
        Intervention3_rf_outcome=[static, ones],
        n_simul=n_simul, nsamples=0, seed=seed, sim_trunc=False,
    )
    model.fit()
    month = horizon * MONTHS_PER_YEAR
    risks = np.asarray(model.g_results, dtype=float)[:, month]
    if not np.isfinite(risks).all() or np.any((risks < 0) | (risks > 1)):
        raise ValueError(f"Invalid simulated risks at year {horizon}")
    natural_course, r00, r10, r11 = risks
    days = horizon * DAYS_PER_YEAR
    km = KaplanMeierFitter().fit(baseline["time_to_event"], baseline["event"])
    return {
        "followup_years": horizon,
        "N_unique_subjects": len(baseline),
        "N_at_risk_horizon": int(baseline["time_to_event"].ge(days).sum()),
        "deaths_full_followup": int(baseline["event"].sum()),
        "censored_full_followup": int(baseline["event"].eq(0).sum()),
        "median_followup_years": float(baseline["time_to_event"].median() / DAYS_PER_YEAR),
        "max_followup_years": float(baseline["time_to_event"].max() / DAYS_PER_YEAR),
        "observed_risk_horizon": 1 - float(km.predict(days)),
        "natural_course_risk_horizon": natural_course,
        "R00": r00, "R10": r10, "R11": r11,
        "direct_pp": 100 * (r10 - r00),
        "indirect_pp": 100 * (r11 - r10),
        "total_pp": 100 * (r11 - r00),
    }
