from pathlib import Path


def clock_output_root(config):
    """Resolve local clock run storage for current and archived configurations."""
    user = config["username"]
    return Path("outputs") / ("clock_runs" if user == "sophie" else user)
