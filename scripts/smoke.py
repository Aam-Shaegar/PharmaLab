import json
import os
import uuid
from http.cookiejar import CookieJar
from urllib.request import HTTPCookieProcessor, Request, build_opener


def main():
    base = os.getenv("BASE_URL", "http://localhost:8080").rstrip("/")
    client = build_opener(HTTPCookieProcessor(CookieJar()))
    headers = {"Content-Type": "application/json", "Origin": base}

    def call(path, body=None, key=None):
        metadata = dict(headers)
        if key:
            metadata["Idempotency-Key"] = key
        request = Request(
            base + path,
            headers=metadata,
            data=None if body is None else json.dumps(body).encode(),
        )
        with client.open(request, timeout=30) as response:
            return None if response.status == 204 else json.load(response)

    call("/healthz")
    call("/readyz")
    session = call(
        "/api/v1/auth/login",
        {"email": os.environ["E2E_EMAIL"], "password": os.environ["E2E_PASSWORD"]},
    )
    headers["X-CSRF-Token"] = session["csrf_token"]
    project = call("/api/v1/projects", {"name": "Smoke " + str(uuid.uuid4())})
    path = "/api/v1/projects/" + project["id"] + "/predictions"
    payload = {
        "smiles": "CCO",
        "property_id": "aqueous_solubility",
        "include_uncertainty": True,
        "include_similarity": True,
    }
    key = str(uuid.uuid4())
    prediction = call(path, payload, key)
    retried = call(path, payload, key)
    stored = call("/api/v1/predictions/" + prediction["id"])
    if (
        prediction["id"] != retried["id"]
        or prediction["prediction"] != stored["prediction"]
        or prediction["model"] != stored["model"]
    ):
        raise ValueError("Stored prediction differs from the original response")
    call("/api/v1/auth/logout", {})
    print(
        json.dumps(
            {
                "project": project["id"],
                "model": stored["model"],
                "ethanol_logs": stored["prediction"],
            }
        )
    )


if __name__ == "__main__":
    main()
