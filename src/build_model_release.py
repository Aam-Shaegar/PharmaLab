from argparse import ArgumentParser

from pharmalab.serving.contracts import RELEASE_PATH, TRUST_FILE
from pharmalab.serving.release import build_releases


def main():
    parser = ArgumentParser()
    parser.add_argument("--output", default=RELEASE_PATH)
    parser.add_argument("--trust-file", default=TRUST_FILE)
    parser.add_argument("--write-lock", action="store_true")
    args = parser.parse_args()
    releases = build_releases(
        output=args.output, trust_file=args.trust_file, write_lock=args.write_lock
    )
    for entry in releases["models"]:
        print(
            entry["model_id"],
            entry["version"],
            entry["state"],
            entry["manifest_sha256"],
        )


if __name__ == "__main__":
    main()
