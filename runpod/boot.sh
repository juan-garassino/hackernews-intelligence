#!/usr/bin/env bash
# Runs inside the pod (any public image with python3). Env from launch.py: JOB, RUN_ID, BUCKET, PREFIX,
#   GCS_ACCESS_TOKEN (~1 h), RUNPOD_API_KEY (self-terminate), TIME_BUDGET (s), DATA_FILES, PIP
#   optional GIT_REPO (owner/repo) + GIT_REF (commit): code from GitHub instead of the storage bundle
# Gets code + data, runs `python -m $JOB`, pushes /out to gs://$BUCKET/$PREFIX/runs/$RUN_ID/, then deletes its own
# pod, whatever happened. A rerun after a container restart stops at once (STATUS already there).
set -uo pipefail
mkdir -p /out /work && cd /work
exec > >(tee -a /out/run.log) 2>&1
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
cat > /gcs.py <<'PY'
import json, os, sys, urllib.parse, urllib.request
B, T = os.environ["BUCKET"], os.environ["GCS_ACCESS_TOKEN"]
def req(url, data=None, method="GET", ctype=None):
    headers = {"Authorization": f"Bearer {T}", **({"Content-Type": ctype} if ctype else {})}
    r = urllib.request.Request(url, data=data, method=method, headers=headers)
    return urllib.request.urlopen(r, timeout=600)
cmd = sys.argv[1]
if cmd == "get":
    url = f"https://storage.googleapis.com/storage/v1/b/{B}/o/{urllib.parse.quote(sys.argv[2], safe='')}?alt=media"
    with req(url) as r, open(sys.argv[3], "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
elif cmd == "put":
    name = urllib.parse.quote(sys.argv[3], safe="")
    with open(sys.argv[2], "rb") as f:
        url = f"https://storage.googleapis.com/upload/storage/v1/b/{B}/o?uploadType=media&name={name}"
        req(url, f.read(), "POST", "application/octet-stream").read()
elif cmd == "terminate":
    q = json.dumps({"query": 'mutation { podTerminate(input: {podId: "%s"}) }' % os.environ["RUNPOD_POD_ID"]}).encode()
    url = f"https://api.runpod.io/graphql?api_key={os.environ['RUNPOD_API_KEY']}"
    r = urllib.request.Request(url, data=q, headers={"Content-Type": "application/json"})
    print(urllib.request.urlopen(r, timeout=60).read().decode())
PY
get() { python3 /gcs.py get "$1" "$2"; }
push() {  # every file in /out → gs://$BUCKET/$PREFIX/runs/$RUN_ID/
  for f in $(cd /out && find . -type f | sed 's|^\./||'); do
    python3 /gcs.py put "/out/$f" "$PREFIX/runs/$RUN_ID/$f" || log "upload failed: $f"
  done
}
terminate() {  # RunPod API: delete this pod, then wait for the end
  log "deleting pod ${RUNPOD_POD_ID:-?}"; python3 /gcs.py terminate || log "self-terminate failed"; sleep infinity
}
finish() { trap - TERM; echo "$1" > /out/STATUS; log "$1"; push; terminate; }  # runs once
trap 'finish "failed: signal"' TERM

if get "$PREFIX/runs/$RUN_ID/STATUS" /tmp/old_status 2>/dev/null; then  # a container restart: do not train twice
  log "already ran ($(cat /tmp/old_status)), stopping"; terminate
fi
log "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo none)"
if [ -n "${GIT_REPO:-}" ]; then  # code from GitHub: this exact commit as a tar.gz, no git needed
  log "code: github.com/$GIT_REPO @ ${GIT_REF:-main}"
  url="https://codeload.github.com/$GIT_REPO/tar.gz/${GIT_REF:-main}"
  python3 -c "import urllib.request, sys; urllib.request.urlretrieve(sys.argv[1], 'code.tgz')" "$url" \
    && tar xzf code.tgz --strip-components=1 && rm code.tgz || finish "failed: code from github"
else  # code from storage: the bundle uploaded by run_*.sh (works for code not pushed yet)
  get "$PREFIX/code/bundle.tgz" code.tgz && tar xzf code.tgz || finish "failed: code"
fi
for f in ${DATA_FILES:-}; do get "$PREFIX/data/$f" "$f" && tar xf "$f" && rm "$f" || finish "failed: data $f"; done
log "installing: ${PIP:-nothing}"
[ -n "${PIP:-}" ] && PIP_BREAK_SYSTEM_PACKAGES=1 python3 -m pip install -q --no-cache-dir ${PIP} 2>&1 | tail -3
( while true; do sleep 300; push; done ) &  # partial results survive a crash or an expired token
log "running $JOB"
if timeout "${TIME_BUDGET:-2700}" python3 -m $JOB; then finish "done"; else finish "failed: exit $?"; fi
