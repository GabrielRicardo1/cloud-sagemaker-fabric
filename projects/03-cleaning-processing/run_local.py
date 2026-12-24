"""Runs the job on this machine, with the same folder layout SageMaker mounts in the container.

Reads the request from build_request (the same one that would go to AWS), swaps the S3
paths for local folders and copies each input to its LocalPath, under a temporary root
that stands in for /opt/ml/processing. Then it runs the entrypoint and copies back
whatever was left in the output folder. If the request is built wrong (script or data
in the wrong place), it breaks here the same way it would break on SageMaker.

    python run_local.py
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from processing_job import LOCAL_BASE, build_request

HERE = Path(__file__).parent
FAKE_ENV = {"bucket": "local", "region": "us-east-1",
            "role_arn": "arn:aws:iam::000000000000:role/local"}


def run(dest=None, source=None):
    source = Path(source or HERE / "data")
    dest = Path(dest or HERE / "output_local")
    request = build_request("local", FAKE_ENV)
    # keyed by the request's InputName
    origin = {"dados": source / "raw_data.csv", "code": HERE / "clean_data.py"}

    with tempfile.TemporaryDirectory() as root:
        def local(path):
            return Path(root) / Path(path).relative_to(LOCAL_BASE)

        for inp in request["ProcessingInputs"]:
            folder = local(inp["S3Input"]["LocalPath"])
            folder.mkdir(parents=True)
            shutil.copy(origin[inp["InputName"]], folder)

        output = local(request["ProcessingOutputConfig"]["Outputs"][0]["S3Output"]["LocalPath"])
        output.mkdir(parents=True)

        # the entrypoint comes from the request; only the python and the root change
        _, script = request["AppSpecification"]["ContainerEntrypoint"]
        cmd = [sys.executable, str(local(script)),
               "--input", str(local(f"{LOCAL_BASE}/input/dados")), "--output", str(output)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"the job failed:\n{r.stdout}{r.stderr}")

        dest.mkdir(exist_ok=True)
        for file in output.iterdir():
            shutil.copy(file, dest)
    # in the log, the temporary folder shows up with the name it would have in the container
    return dest, r.stdout.strip().replace(str(Path(root)), LOCAL_BASE).replace("\\", "/")


if __name__ == "__main__":
    folder, log = run()
    print(log)
    print(f"output copied to {folder}")
