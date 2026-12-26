#!/usr/bin/env bash
# Usage: bash repro/experiment.sh LOCAL_QWEN CANONICAL_DATA NEW_OUTPUT_DIR
set -euo pipefail
if [ "$#" -ne 3 ]; then echo 'Expected: LOCAL_QWEN CANONICAL_DATA NEW_OUTPUT_DIR' >&2; exit 2; fi
base=$(realpath "$1"); data=$(realpath "$2"); out=$(realpath -m "$3")
mkdir -p "$(dirname "$out")"; mkdir "$out"
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
common=(--data "$data" --device "${DEVICE:-cuda}" --seed "${SEED:-42}")
limits=(--pixels "${PIXELS:-112896}" --depth "${DEPTH:-2}" --length "${LENGTH:-16}")
# Matched architecture and decoding budget before/after training, not the paper baseline.
python -m repro.run eval "${common[@]}" "${limits[@]}" --base "$base" --output "$out/baseline"
python -m repro.run train "${common[@]}" "${limits[@]}" --base "$base" --output "$out/train" --teacher "${TEACHER:-contrast}" --epochs "${EPOCHS:-1}" --warmup "${WARMUP:-0}" --steps "${STEPS:-0}" --group "${GROUP:-4}" --off-group "${OFF_GROUP:-4}"
python -m repro.run eval "${common[@]}" --run "$out/train" --output "$out/trained"
python - "$out" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1]); a,b=[json.loads((p/s/'metrics.json').read_text()) for s in ('baseline','trained')]
assert all(a[k]==b[k] for k in ('split','n','base_sha256','data_sha256','depth','length','pixels'))
r=dict(n=a['n'],before=a['normalized_exact_match'],after=b['normalized_exact_match'],delta_pp=100*(b['correct']-a['correct'])/a['n']);print(r); (p/'comparison.json').write_text(json.dumps(r,indent=2)+'\n')
PY
