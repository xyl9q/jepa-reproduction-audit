#!/bin/bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
    echo "usage: $0 /path/to/RoboTwin" >&2
    exit 2
fi

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
robotwin_root="$(cd "$1" && pwd)"
target="${robotwin_root}/XPolicyLab/policy/intent_jepa"

mkdir -p "${target}"
cp -f \
    "${project_root}/adapters/intent_jepa/__init__.py" \
    "${project_root}/adapters/intent_jepa/model.py" \
    "${project_root}/adapters/intent_jepa/deploy.py" \
    "${project_root}/adapters/intent_jepa/deploy.yml" \
    "${project_root}/adapters/intent_jepa/setup_eval_policy_server.sh" \
    "${target}/"
chmod +x "${target}/setup_eval_policy_server.sh"
cp -f "${project_root}/adapters/robotwin/handover_block_spatial_ood.py" \
    "${robotwin_root}/envs/handover_block_spatial_ood.py"
cp -f "${robotwin_root}/description/task_instruction/handover_block.json" \
    "${robotwin_root}/description/task_instruction/handover_block_spatial_ood.json"
echo "installed intent_jepa adapter at ${target}"
