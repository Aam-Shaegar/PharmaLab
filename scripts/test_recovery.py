import csv
import json
import math
import os
import secrets
import socket
import subprocess
import time
import uuid
from http.cookiejar import CookieJar
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import HTTPCookieProcessor, Request, build_opener


def await_result(operation, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = operation()
        if result:
            return result
        time.sleep(0.5)
    raise TimeoutError("Timed out waiting for recovery")


def main():
    name = "pharmalab-recovery-" + uuid.uuid4().hex[:12]
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    password = secrets.token_hex(24)
    env = os.environ | {
        "DEV_PORT": str(port),
        "PHARMALAB_DOMAIN": "localhost",
        "POSTGRES_DB": "pharmalab",
        "POSTGRES_USER": "pharmalab",
        "POSTGRES_PASSWORD": password,
        "DATABASE_URL": f"postgresql://pharmalab:{password}@postgres:5432/pharmalab",
    }
    prefix = [
        "docker",
        "compose",
        "-p",
        name,
        "-f",
        "compose.yaml",
        "-f",
        "compose.dev.yaml",
    ]

    def compose(*args, **kwargs):
        return subprocess.run(
            [*prefix, *args], env=env, check=True, text=True, **kwargs
        )

    base = f"http://localhost:{port}"
    opener = build_opener(HTTPCookieProcessor(CookieJar()))
    headers = {"Origin": base}

    def call(path, data=None, key=None):
        metadata = dict(headers)
        if key:
            metadata["Idempotency-Key"] = key
        body = None
        if data is not None:
            plain = isinstance(data, str)
            metadata["Content-Type"] = "text/csv" if plain else "application/json"
            body = (data if plain else json.dumps(data)).encode()
        with opener.open(
            Request(base + "/api/v1" + path, data=body, headers=metadata), timeout=15
        ) as result:
            return (
                json.load(result)
                if "application/json" in result.headers["Content-Type"]
                else result.read().decode()
            )

    try:
        compose("up", "--no-build", "-d", "--wait", "--wait-timeout", "160")
        email = "recovery@example.invalid"
        compose(
            "exec",
            "-T",
            "api",
            "admin",
            "create",
            "-email",
            email,
            input=password + "\n",
        )
        headers["X-CSRF-Token"] = call(
            "/auth/login", {"email": email, "password": password}
        )["csrf_token"]
        project = call("/projects", {"name": "Worker recovery"})["id"]
        payload = {
            "smiles": "CCO",
            "property_id": "aqueous_solubility",
            "include_uncertainty": True,
        }
        predict_path = f"/projects/{project}/predictions"
        initial = call(predict_path, payload, str(uuid.uuid4()))

        size = 1000
        data = "id,smiles\n" + "".join(f"{i},CCO\n" for i in range(size))
        job = uuid.UUID(
            call(f"/projects/{project}/batch-jobs", data, str(uuid.uuid4()))["id"]
        )
        path = f"/jobs/{job}"

        def partial():
            count = call(path)["succeeded"]
            if count == size:
                raise RuntimeError("The batch finished before interruption")
            return count

        before = await_result(partial, 30)
        started = time.monotonic()
        compose("restart", "--timeout", "0", "api")

        def finished():
            try:
                status = call(path)
            except HTTPError as error:
                if error.code not in {502, 503, 504}:
                    raise
                return None
            except URLError:
                return None
            if status["status"] in {"FAILED", "CANCELLED"}:
                raise RuntimeError(f"Worker recovery ended in {status['status']}")
            return status if status["status"] == "COMPLETED" else None

        final = await_result(finished, 180)
        duration = time.monotonic() - started
        rows = list(csv.DictReader(call(path + "/export?format=csv").splitlines()))
        if (
            final["succeeded"] != size
            or len(rows) != size
            or {r["input_id"] for r in rows} != {str(i) for i in range(size)}
        ):
            raise RuntimeError("Export contains missing or duplicated inputs")
        if any(
            r["status"] != "SUCCEEDED"
            or not math.isclose(
                float(r["predicted_logs"]), initial["prediction"], abs_tol=0.0001
            )
            for r in rows
        ):
            raise RuntimeError("Recovered predictions differ from the live model")
        sql = f"""SELECT count(*), count(DISTINCT j.ordinal), count(DISTINCT p.id)
            FROM job_items j JOIN predictions p ON p.job_item_id=j.id AND p.id=j.prediction_id
            WHERE j.job_id='{job}'"""
        stored = compose(
            "exec",
            "-T",
            "postgres",
            "psql",
            "-U",
            "pharmalab",
            "-Atc",
            sql,
            capture_output=True,
        ).stdout.strip()
        if stored != "|".join([str(size)] * 3):
            raise RuntimeError("Database and export differ")

        compose("stop", "ml")
        key = str(uuid.uuid4())
        try:
            call(predict_path, payload, key)
        except HTTPError as error:
            if error.code not in {503, 504}:
                raise
            outage = error.code
        else:
            raise RuntimeError("Prediction succeeded during a complete ML outage")
        compose("up", "--no-build", "-d", "--wait", "ml")
        recovered = call(predict_path, payload, key)
        if recovered["model"] != initial["model"] or not math.isclose(
            recovered["prediction"], initial["prediction"], abs_tol=0.0001
        ):
            raise RuntimeError("Prediction differed after restoring the service")
        report = {
            "completed_before_restart": before,
            "exported_after_restart": size,
            "database_rows": stored,
            "recovery_seconds": round(duration, 2),
            "ml_outage_http": outage,
            "restored_model": recovered["model"],
        }
        target = Path("reports/platform/recovery.json")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report))
    finally:
        compose("down", "--volumes", "--timeout", "5")


if __name__ == "__main__":
    main()
