#!/bin/bash
# CS-552 — submit an interactive RCP job with Jupyter Lab.
#
# This launcher intentionally stays close to the course reference script. It
# only adds a lightweight editable install when /scratch/rpnr is present, then
# starts Jupyter from /scratch.

set -euo pipefail

GASPAR="${GASPAR:-gaspar}"
GROUP="${GROUP:-g06}"

if [[ "${GASPAR}" == "gaspar" || -z "${GASPAR}" ]]; then
    echo "ERROR: set GASPAR to the EPFL username of the person launching this job." >&2
    echo "For the submitted notebooks/submit.sh, GASPAR may stay as 'gaspar' because TAs will replace it." >&2
    exit 1
fi

if [[ "${GROUP}" == "gXX" || -z "${GROUP}" ]]; then
    echo "ERROR: set GROUP to your team number, for example g06." >&2
    exit 1
fi

GPUS=1
NODE="${NODE:-a100-40g}"
SUFFIX="${1:-lab}"
JOB_NAME="cs552-${GASPAR}-${GROUP}-${SUFFIX}-$(date +%H%M%S)"
PROJECT="course-cs-552-${GASPAR}"
IMAGE="${IMAGE:-registry.rcp.epfl.ch/course-cs-552/base-vllm:v1}"

SCRATCH_PVC="course-cs-552-scratch-${GROUP}"
SHARED_RO_PVC="course-cs-552-shared-ro"
SHARED_RW_PVC="course-cs-552-shared-rw"

echo ">>> Submitting ${JOB_NAME}  (1 GPU)"

runai submit \
  --name "${JOB_NAME}" \
  -p "${PROJECT}" \
  --image "${IMAGE}" \
  --gpu "${GPUS}" \
  --large-shm \
  --interactive \
  --node-pools "${NODE}" \
  --working-dir /scratch \
  --environment HF_HOME=/scratch/hf_cache \
  --environment HF_HUB_ENABLE_HF_TRANSFER=1 \
  --environment WANDB_DIR=/scratch/wandb \
  --existing-pvc "claimname=${SCRATCH_PVC},path=/scratch" \
  --existing-pvc "claimname=${SHARED_RO_PVC},path=/shared-ro" \
  --existing-pvc "claimname=${SHARED_RW_PVC},path=/shared-rw" \
  --command -- /bin/bash -lc "\
    mkdir -p /scratch/hf_cache /scratch/wandb && \
    ln -sf \"\$(command -v python3)\" /usr/local/bin/python && \
    if [[ -f /scratch/rpnr/pyproject.toml ]]; then \
      cd /scratch/rpnr && python -m pip install -e . || echo 'WARNING: pip install -e . failed; continuing to Jupyter.'; \
      if [[ -d /scratch/rpnr/runs/.git ]]; then \
        git -C /scratch/rpnr/runs pull --ff-only || echo 'WARNING: final_results update failed; using existing runs/.'; \
      elif [[ -d /scratch/rpnr/runs/MIMO_V2_5_PRO/traces && -d /scratch/rpnr/runs/MIMO_V2_5_PRO/judgments ]]; then \
        echo 'runs/ already contains final_results data.'; \
      elif [[ ! -e /scratch/rpnr/runs ]]; then \
        git clone https://github.com/rpnr-bench/final_results.git /scratch/rpnr/runs || echo 'WARNING: final_results clone failed; Sections 3-4 need runs/.'; \
      else \
        echo 'WARNING: /scratch/rpnr/runs exists but does not look complete; expected final_results data under runs/.'; \
      fi; \
    fi && \
    cd /scratch && \
    jupyter lab \
      --ip=0.0.0.0 --port=8888 --no-browser --allow-root \
      --ServerApp.root_dir=/scratch \
      --ServerApp.token=\${JUPYTER_TOKEN:-cs552}"

cat <<EOF

>>> Job submitted: ${JOB_NAME}

Watch it start:    runai describe job ${JOB_NAME} -p ${PROJECT}
Stream logs:       runai logs -f ${JOB_NAME} -p ${PROJECT}
When Running:      runai port-forward ${JOB_NAME} --port 8888:8888 -p ${PROJECT}
Then open:         http://localhost:8888  (token: cs552)
Shell in pod:      runai bash ${JOB_NAME} -p ${PROJECT}
Stop the job:      runai delete job ${JOB_NAME} -p ${PROJECT}

EOF
