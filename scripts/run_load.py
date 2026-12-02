import argparse
import os
import subprocess
from pathlib import Path


def main():
    directory = Path("reports/platform/load")
    directory.mkdir(exist_ok=True, parents=True)
    cases = [("sequential", "prediction.js", {"LOAD_ITERATIONS": "100"})]
    cases += [
        (f"clients-{n}", "prediction.js", {"LOAD_VUS": str(n), "LOAD_ITERATIONS": "20"})
        for n in (1, 2, 4, 8)
    ]
    cases += [
        ("sustained", "prediction.js", {"LOAD_DURATION": "10m", "LOAD_VUS": "4"}),
        ("batch", "batch.js", {}),
        ("mixed", "mixed_workload.js", {}),
    ]
    parser = argparse.ArgumentParser(
        description="Run local platform load scenarios with a prepared researcher account pool"
    )
    parser.add_argument(
        "--case",
        action="append",
        choices=[case[0] for case in cases],
        help="Run a selected scenario",
    )
    selected = parser.parse_args().case
    for name, script, options in cases:
        if selected and name not in selected:
            continue
        args = [
            "k6",
            "run",
            "--quiet",
            "--summary-export",
            str(directory / f"{name}.json"),
            "tests/load/" + script,
        ]
        subprocess.run(args, env=os.environ | options, check=True)


if __name__ == "__main__":
    main()
