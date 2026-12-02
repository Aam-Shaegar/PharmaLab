import subprocess
import sys
from pathlib import Path

from grpc_tools import protoc

root = Path(__file__).resolve().parents[1]
source = root / "contracts/proto"
package = Path("pharmalab/v1")
target = root / "src"
status = protoc.main(
    [
        "protoc",
        f"-I{source}",
        f"--python_out={target}",
        f"--grpc_python_out={target}",
        str(source / package / "inference.proto"),
    ]
)
if status:
    raise SystemExit(status)
for name in ("inference_pb2.py", "inference_pb2_grpc.py"):
    path = target / package / name
    lines = path.read_text().splitlines(keepends=True)
    path.write_text(
        "".join(line for line in lines if not line.lstrip().startswith("#"))
    )

subprocess.run(
    [sys.executable, "-m", "ruff", "check", "--fix", str(target / package)], check=True
)
