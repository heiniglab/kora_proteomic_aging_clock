"""Cohort summaries and risk-factor definitions for the manuscript notebook."""

import pandas as pd

FACTORS = ["BMI", "Diabetes", "eGFR", "Ever smoking", "Hypertension", "LDL > 130", "Physical activity"]


def cohort(frame):
    """Summarize clinical measurements and their denominators by visit wave."""
    rows = []
    for wave in ("All", "S4", "F4", "FF4"):
        visits = frame if wave == "All" else frame.loc[frame["Cohort"].eq(wave)]
        for name in ["Chron. Age", "Sex (male)", *FACTORS]:
            values = visits[name]
            source = {"BMI": "tbmi", "eGFR": "tgfr_ckd_crcc"}.get(name, name)
            row = {
                "wave": wave,
                "variable": name,
                "visits": len(visits),
                "people": visits["zz"].nunique(),
                "analyzed_visits": values.count(),
                "analyzed_people": visits.loc[values.notna(), "zz"].nunique(),
                "source_missing": visits[source].isna().sum(),
            }
            if name in ("BMI", "eGFR", "Chron. Age"):
                row.update(mean=values.mean(), sd=values.std(), median=values.median(),
                           minimum=values.min(), maximum=values.max())
            else:
                row.update(n_positive=values.eq(1).sum(), n_negative=values.eq(0).sum(),
                           percent_all_visits=100 * values.sum() / len(visits),
                           percent_measured=100 * values.mean())
            rows.append(row)
    return pd.DataFrame(rows)
