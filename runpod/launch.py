"""Start, watch and stop RunPod GPU jobs through RunPod's GraphQL API (plain HTTP, no SDK).

    uv run python launch.py start --job chartcheck.gpu.embed --data charts.tar --pip "keras-hub pandas" [--dry-run]
    uv run python launch.py watch <pod id> --run <run id> [--deadline 50]   delete the pod at the deadline
    uv run python launch.py stop <pod id>
    uv run python launch.py pods

The pod runs boot.sh in a public image (--image): nothing to build or push. Code: from GitHub (--env GIT_REPO=owner/repo
GIT_REF=<commit>) or from the storage bundle gs://BUCKET/PREFIX/code/bundle.tgz. Data and results travel through
gs://BUCKET/PREFIX/ (change BUCKET to yours). The storage token lasts about 1 h: keep jobs under 50 min.
Prices: runpod.io/pricing (an RTX 4090 was $0.89/h in November 2026).
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

GQL = "https://api.runpod.io/graphql"
HERE = Path(__file__).parent
BUCKET, PREFIX = "garassino-ml-artifacts", "project-mvps"
IMAGE = "tensorflow/tensorflow:2.21.0-gpu"
FALLBACK = ["NVIDIA RTX A5000", "NVIDIA RTX A4500", "NVIDIA RTX A4000", "NVIDIA RTX 4000 Ada Generation",
            "NVIDIA RTX 2000 Ada Generation", "NVIDIA GeForce RTX 3090", "NVIDIA GeForce RTX 4090", "NVIDIA A40",
            "NVIDIA L4"]  # no Blackwell: these images lack sm_120


def gql(query: str) -> dict:
    r = requests.post(GQL, params={"api_key": os.environ["RUNPOD_API_KEY"]}, json={"query": query}, timeout=60)
    r.raise_for_status()
    out = r.json()
    if out.get("errors"):
        raise RuntimeError(out["errors"])
    return out["data"]


def fresh_token() -> str:
    """A new 60-minute token from the gcloud application-default refresh token (gcloud's own may be half used up)."""
    adc = json.loads((Path.home() / ".config" / "gcloud" / "application_default_credentials.json").read_text())
    r = requests.post("https://oauth2.googleapis.com/token", timeout=30, data={
        "client_id": adc["client_id"], "client_secret": adc["client_secret"],
        "refresh_token": adc["refresh_token"], "grant_type": "refresh_token"})
    r.raise_for_status()
    assert r.json()["expires_in"] > 3000
    return r.json()["access_token"]


def start(a) -> None:
    run_id = a.run or datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    token = fresh_token()
    env = {"JOB": a.job, "RUN_ID": run_id, "BUCKET": BUCKET, "PREFIX": PREFIX, "GCS_ACCESS_TOKEN": token,
           "RUNPOD_API_KEY": os.environ["RUNPOD_API_KEY"], "TIME_BUDGET": str(a.budget),
           "DATA_FILES": " ".join(a.data), "PIP": a.pip,
           "BOOT_B64": base64.b64encode((HERE / "boot.sh").read_bytes()).decode(),
           **dict(kv.split("=", 1) for kv in a.env)}
    env_gql = ", ".join(f'{{key: "{k}", value: {json.dumps(v)}}}' for k, v in env.items())
    args = 'bash -c \\"echo $BOOT_B64 | base64 -d > /boot.sh && bash /boot.sh\\"'
    q = (f'mutation {{ podFindAndDeployOnDemand(input: {{ cloudType: {a.cloud}, gpuCount: 1, gpuTypeId: "{a.gpu}", '
         f'name: "project-mvps-{run_id}", imageName: "{a.image}", containerDiskInGb: {a.disk}, volumeInGb: 0, '
         f'minVcpuCount: 4, minMemoryInGb: 15, dockerArgs: "{args}", env: [{env_gql}] }}) '
         f'{{ id machineId costPerHr }} }}')
    if a.dry_run:
        print(q.replace(token, "***").replace(os.environ["RUNPOD_API_KEY"], "***")[:3000])
        return
    gpus = [a.gpu] + [g for g in FALLBACK if g != a.gpu]
    for cloud in ("SECURE", "COMMUNITY") if a.cloud == "SECURE" else ("COMMUNITY",):
        for gpu in gpus:
            try:
                pod = gql(q.replace(f'gpuTypeId: "{a.gpu}"', f'gpuTypeId: "{gpu}"')
                          .replace(f"cloudType: {a.cloud}", f"cloudType: {cloud}"))["podFindAndDeployOnDemand"]
            except RuntimeError as e:
                print(f"{gpu} ({cloud}): {str(e)[:80]}", file=sys.stderr)
                continue
            print(json.dumps({"pod": pod["id"], "run": run_id, "gpu": gpu, "cloud": cloud,
                              "cost_per_hr": pod["costPerHr"]}))
            return
    sys.exit("no GPU available in the list")


def pods(_=None) -> list:
    data = gql("query { myself { pods { id name desiredStatus costPerHr runtime { uptimeInSeconds } } } }")
    out = data["myself"]["pods"]
    print(json.dumps(out, indent=1))
    return out


def stop(a) -> None:
    gql(f'mutation {{ podTerminate(input: {{podId: "{a.pod}"}}) }}')
    print("deleted", a.pod)


def watch(a) -> None:
    """Wait until the run's STATUS file exists or the deadline passes; delete the pod either way."""
    t0, status = time.time(), None
    while time.time() - t0 < a.deadline * 60:
        r = subprocess.run(["gcloud", "storage", "cat", f"gs://{BUCKET}/{PREFIX}/runs/{a.run}/STATUS"],
                           capture_output=True, text=True)
        if r.returncode == 0:
            status = r.stdout.strip()
            break
        if not any(p["id"] == a.pod for p in gql("query { myself { pods { id } } }")["myself"]["pods"]):
            status = "pod gone without a STATUS file"
            break
        time.sleep(30)
    time.sleep(20)
    alive = [p for p in pods() if p["id"] == a.pod]
    if alive:
        stop(argparse.Namespace(pod=a.pod))
    print("status:", status or f"deadline {a.deadline} min reached")
    sys.exit(0 if status == "done" else 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start")
    s.add_argument("--job", required=True)
    s.add_argument("--run")
    s.add_argument("--data", nargs="*", default=[])
    s.add_argument("--pip", default="")
    s.add_argument("--env", nargs="*", default=[])
    s.add_argument("--gpu", default="NVIDIA RTX A5000")
    s.add_argument("--image", default=IMAGE)
    s.add_argument("--cloud", default="SECURE", choices=["SECURE", "COMMUNITY"])
    s.add_argument("--disk", type=int, default=40)
    s.add_argument("--budget", type=int, default=2700, help="seconds before the job is cut")
    s.add_argument("--dry-run", action="store_true")
    w = sub.add_parser("watch")
    w.add_argument("pod")
    w.add_argument("--run", required=True)
    w.add_argument("--deadline", type=int, default=50)
    st = sub.add_parser("stop")
    st.add_argument("pod")
    sub.add_parser("pods")
    a = ap.parse_args()
    {"start": start, "watch": watch, "stop": stop, "pods": pods}[a.cmd](a)


if __name__ == "__main__":
    main()
