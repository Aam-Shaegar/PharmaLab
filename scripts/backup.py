import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POSTGRES_IMAGE = "postgres:18.3-bookworm@sha256:80630f83606d8db77d30b3851b16a9f78be2d0d4dda6f7b82a1fdca5ebe3acba"
NAME = re.compile(r"pharmalab-\d{8}T\d{6}Z-[0-9a-f]{8}")
TABLES = (
    "users",
    "sessions",
    "projects",
    "molecules",
    "properties",
    "model_versions",
    "predictions",
    "jobs",
    "job_items",
    "explanations",
    "audit_events",
)


def run(args, **kwargs):
    return subprocess.run(args, check=True, **kwargs)


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def backup(destination, releases):
    now = datetime.now(UTC)
    destination.mkdir(parents=True, exist_ok=True, mode=0o700)
    suffix = now.strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    final = destination / ("pharmalab-" + suffix)
    with tempfile.TemporaryDirectory(dir=destination, prefix=".staging-") as stage:
        path = Path(stage)
        if os.environ.get("PGDATABASE"):
            command = ["pg_dump", "--format=custom", "--no-owner", "--no-acl"]
        else:
            command = [
                "docker",
                "compose",
                "exec",
                "-T",
                "postgres",
                "sh",
                "-ec",
                'exec pg_dump -U "$POSTGRES_USER" -d "$POSTGRES_DB" -Fc --no-owner --no-acl',
            ]
        with (path / "database.dump").open("wb") as stream:
            run(command, stdout=stream, cwd=ROOT)
        shutil.copytree(releases, path / "models")
        shutil.copytree(ROOT / "public/research", path / "research")
        for document in ("research_report.md", "model_cards.md", "dataset.md"):
            shutil.copy(ROOT / "docs" / document, path / "research" / document)
        shutil.copy(
            ROOT / "src/pharmalab/serving/release_lock.json", path / "release_lock.json"
        )
        commit = run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
        ).stdout.strip()
        manifest = {
            "schema": 1,
            "created_at": now.isoformat(),
            "commit": commit,
            "files": {
                p.relative_to(path).as_posix(): checksum(p)
                for p in sorted(path.rglob("*"))
                if p.is_file()
            },
        }
        (path / "backup.json").write_text(json.dumps(manifest, indent=2) + "\n")
        path.rename(final)
    for older in destination.iterdir():
        if (
            NAME.fullmatch(older.name)
            and older.is_dir()
            and not older.is_symlink()
            and (older / "backup.json").is_file()
        ):
            stamp = datetime.strptime(
                older.name.split("-")[1], "%Y%m%dT%H%M%SZ"
            ).replace(tzinfo=UTC)
            if stamp < now - timedelta(days=14):
                shutil.rmtree(older)
    print(final)


def restore(archive):
    from pharmalab.serving.model_registry import RuntimeModelRegistry

    started = time.monotonic()
    manifest = json.loads((archive / "backup.json").read_text())
    actual = {
        p.relative_to(archive).as_posix(): checksum(p)
        for p in archive.rglob("*")
        if p.is_file() and p != archive / "backup.json"
    }
    if manifest["schema"] != 1 or actual != manifest["files"]:
        raise ValueError("Backup file inventory or SHA-256 differs")
    if checksum(archive / "release_lock.json") != checksum(
        ROOT / "src/pharmalab/serving/release_lock.json"
    ):
        raise ValueError("Use the checkout containing the trusted model release")
    registry = RuntimeModelRegistry(archive / "models")
    ethanol = float(registry.get_model().predict(["CCO"])[0])
    if not math.isfinite(ethanol):
        raise ValueError("Restored model returned a non-finite ethanol prediction")
    name = "pharmalab-restore-" + uuid.uuid4().hex[:12]
    run(
        [
            "docker",
            "run",
            "--detach",
            "--name",
            name,
            "--network",
            "none",
            "--env",
            "POSTGRES_HOST_AUTH_METHOD=trust",
            POSTGRES_IMAGE,
        ],
        stdout=subprocess.DEVNULL,
    )
    try:
        exec_db = ["docker", "exec", "-i", name]
        deadline = time.monotonic() + 90
        while subprocess.run(
            [*exec_db, "pg_isready", "-U", "postgres", "-h", "127.0.0.1"],
            check=False,
            stdout=subprocess.DEVNULL,
        ).returncode:
            if time.monotonic() > deadline:
                raise TimeoutError("Restore database did not start")
            time.sleep(0.5)
        with (archive / "database.dump").open("rb") as stream:
            run(
                [
                    *exec_db,
                    "pg_restore",
                    "--single-transaction",
                    "--exit-on-error",
                    "--no-owner",
                    "--no-acl",
                    "-U",
                    "postgres",
                    "-d",
                    "postgres",
                ],
                stdin=stream,
            )
        sql = " UNION ALL ".join(
            f"SELECT '{table}',count(*) FROM {table}" for table in TABLES
        )
        counts = run(
            [*exec_db, "psql", "-At", "-F", ",", "-U", "postgres", "-c", sql],
            capture_output=True,
            text=True,
        ).stdout.splitlines()
        print(
            json.dumps(
                {
                    "restored_rows": {
                        a: int(b) for a, b in (line.split(",") for line in counts)
                    },
                    "models_loaded": len(registry.models),
                    "ethanol_logs": ethanol,
                    "active": registry.active,
                    "seconds": round(time.monotonic() - started, 2),
                }
            )
        )
    finally:
        run(["docker", "container", "rm", "-fv", name], stdout=subprocess.DEVNULL)


def release_volume():
    if "RELEASE_VOLUME" in os.environ or os.environ.get("PGDATABASE"):
        return Path(os.getenv("RELEASE_VOLUME", ROOT / "artifacts/releases")).resolve()
    config = run(
        ["docker", "compose", "config", "--format", "json", "ml"],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    mounts = json.loads(config.stdout)["services"]["ml"]["volumes"]
    (source,) = [
        mount["source"]
        for mount in mounts
        if mount["target"] == "/models" and mount["type"] == "bind"
    ]
    return Path(source).resolve()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["backup", "restore-test"])
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    if args.action == "restore-test":
        if not args.archive:
            parser.error("--archive must identify a trusted backup")
        restore(args.archive.resolve())
    else:
        if not os.environ.get("BACKUP_DIR"):
            parser.error("Set BACKUP_DIR to a protected backup volume")
        backup(
            Path(os.environ["BACKUP_DIR"]).resolve(),
            release_volume(),
        )


if __name__ == "__main__":
    main()
