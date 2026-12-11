"""Shared clinical loader for the S4 survival g-computation runs."""
import sys

import pandas as pd
import yaml


def validate_input_data(df, risk_factors):
    required_columns = {
        "zz",
        "Timepoint",
        "Chron. Age",
        "res_age",
        "time_to_event",
        "event",
        *risk_factors.keys(),
    }
    missing_columns = sorted(required_columns.difference(df.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")


def load_survival_data(repo_root, analysis_config):
    scripts_dir = repo_root / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))

    from datamodule import ProteoDataModule

    user_name = analysis_config["user_name"]
    data_config_path = repo_root / "users" / user_name / "config.yaml"
    with open(data_config_path, "r") as file:
        data_config = yaml.safe_load(file)

    data_module = ProteoDataModule(data_config, 10, 0)
    resage_df = data_module.df_newresage.copy()
    data_module.prepare_data()
    data_module.setup()

    df_add = pd.read_csv(
        analysis_config["df_add_path"],
        delimiter=analysis_config.get("df_add_delimiter", ";"),
        index_col=0,
    )
    data_module.create_table_describing_cohort(resage_df, df_add, variables=[])
    return data_module.surv_surv.copy()
