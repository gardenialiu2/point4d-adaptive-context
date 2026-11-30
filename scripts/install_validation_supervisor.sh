#!/usr/bin/env bash
# Run from the isolated checkout on the newly approved Linux task host.
# --check-only writes the reviewed unit under ignored outputs; it never calls sudo.
set -euo pipefail

check_only=false
parallel_by_video=false
while [[ $# -gt 0 ]]; do
    case $1 in
        --check-only) check_only=true ;;
        --parallel-by-video) parallel_by_video=true ;;
        *) echo 'Usage: bash scripts/install_validation_supervisor.sh [--check-only] [--parallel-by-video]' >&2; exit 2 ;;
    esac
    shift
done
if [[ $(uname -s) != Linux ]]; then
    echo 'The validation supervisor requires a Linux systemd host.' >&2
    exit 1
fi

task_root=$(pwd -P)
task_python="$task_root/.venv/bin/python"
owner_file="$task_root/outputs/validation-owner.json"
declaration="$task_root/configs/requested-validation-single-pass/declaration.json"
if [[ $parallel_by_video == true ]]; then
    declaration="$task_root/configs/requested-validation-parallel/declaration.json"
fi
worker_script="$task_root/scripts/run_validation_worker.py"
token_file=/dev/shm/point4d-validation-token
unit_name=point4d-validation-sweep-20261129.service
unit_output="$task_root/outputs/validation-supervisor/$unit_name"

if [[ ! -x $task_python || ! -f $worker_script || ! -f $owner_file || ! -f $declaration ]]; then
    echo 'Missing pinned virtualenv, worker, approved owner record, or single-pass declaration.' >&2
    exit 1
fi
if [[ ! -f $token_file || ! -s $token_file || -L $token_file ]]; then
    echo 'The RAM-backed API token file must exist, be nonempty, and not be a symlink.' >&2
    exit 1
fi

# Validate explicit approval and live-backup gates before even producing an armed
# unit. Only the file metadata is examined here; the API token is never printed or
# embedded in the unit. The worker consumes and unlinks it after starting.
"$task_python" - "$task_root" "$owner_file" "$declaration" "$unit_output" <<'PY'
import importlib.util
import json
import os
from pathlib import Path
import pwd
import stat
import sys
import time

root, owner_path, declaration_path, destination = map(Path, sys.argv[1:])
spec = importlib.util.spec_from_file_location('validation_worker_install', root / 'scripts/run_validation_worker.py')
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)
from adaptive_point4d.validation_recovery import PROTECTED_PREEXISTING_UUIDS
owner = json.loads(owner_path.read_text())
deadline = worker.execution_deadline(owner, time.time())
if owner.get('creation_recorded') is not True:
    raise ValueError('task instance creation has not been recorded')
if not owner.get('uuid') or owner['uuid'] in PROTECTED_PREEXISTING_UUIDS:
    raise ValueError('missing or protected preexisting task UUID')
if owner['uuid'] in owner.get('protected_preexisting_uuids', []):
    raise ValueError('task UUID is marked preexisting')
credential = Path('/dev/shm/point4d-validation-token').stat()
ubuntu_uid = pwd.getpwnam('ubuntu').pw_uid
if (credential.st_uid != ubuntu_uid or stat.S_IMODE(credential.st_mode) & 0o077
        or not stat.S_IMODE(credential.st_mode) & 0o400):
    raise ValueError('RAM token must be readable by ubuntu and inaccessible to group/other users')
declaration = json.loads(declaration_path.read_text())
if (declaration.get('measured_runs') != 76 or declaration.get('warmup_runs') != 0
        or len(declaration.get('jobs', [])) != 76):
    raise ValueError('expected the frozen 76-run, zero-warmup declaration')

def quoted(value):
    value = str(value)
    if '\n' in value or '\r' in value or '\0' in value:
        raise ValueError('unit path contains a forbidden control character')
    # systemd expands percent specifiers even inside quoted values.
    return '"' + value.replace('\\', '\\\\').replace('"', '\\"').replace('%', '%%') + '"'

python = root / '.venv/bin/python'
command = [python, root / 'scripts/run_validation_worker.py',
           '--owner', owner_path, '--api-token-file', '/dev/shm/point4d-validation-token',
           '--declaration', declaration_path]
unit = '\n'.join([
    '[Unit]',
    'Description=Point4D approved single-pass validation supervisor',
    'Wants=network-online.target',
    'After=network-online.target',
    '',
    '[Service]',
    'Type=simple',
    'User=ubuntu',
    'Group=ubuntu',
    # WorkingDirectory consumes a single path, not a shell-style argument list.
    # Quoting it would make the leading quote part of the path on systemd252.
    'WorkingDirectory=' + str(root).replace('%', '%%'),
    'Environment=' + quoted('PATH=' + str(root / '.venv/bin') + ':/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin'),
    'Environment=PYTHONUNBUFFERED=1',
    'ExecStart=' + ' '.join(quoted(part) for part in command),
    # The worker handles SIGTERM, stops its own child group, then snapshots and
    # deletes. Do not kill those children or the recovery retry loop prematurely.
    'KillMode=mixed',
    'KillSignal=SIGTERM',
    'TimeoutStopSec=infinity',
    'Restart=no',
    'UMask=0077',
    'StandardOutput=journal',
    'StandardError=journal',
    '',
    '[Install]',
    'WantedBy=multi-user.target',
    '',
])
destination.parent.mkdir(parents=True, exist_ok=True)
destination.write_text(unit)
os.chmod(destination, 0o600)
print('Validated approval, live-backup gate, cap deadline, and single-pass declaration.')
print('Prepared service unit: ' + str(destination))
print('Execution deadline UTC epoch: ' + str(deadline))
PY

if [[ $check_only == true ]]; then
    echo 'Check only: no service installed, started, enabled, or changed.'
    exit 0
fi

if [[ $(id -u) -eq 0 ]]; then
    admin=()
else
    admin=(sudo)
fi

# Never replace an existing service or another task's process. A stopped prior
# unit must be reviewed and removed explicitly before reinstalling this name.
existing_state=$("${admin[@]}" systemctl show "$unit_name" --property=LoadState --value)
if [[ $existing_state != not-found ]]; then
    echo "Refusing to replace existing service $unit_name (LoadState=$existing_state)." >&2
    exit 1
fi
if [[ -e /etc/systemd/system/$unit_name || -e /run/systemd/system/$unit_name ]]; then
    echo "Refusing to overwrite an existing unit file for $unit_name." >&2
    exit 1
fi

"${admin[@]}" install -m 0644 "$unit_output" "/etc/systemd/system/$unit_name"
"${admin[@]}" systemctl daemon-reload
# Do not enable at boot: the credential is consumed once, and an automatic
# restart/reboot launch would require a new ownership and recovery review.
"${admin[@]}" systemctl start "$unit_name"
"${admin[@]}" systemctl is-active --quiet "$unit_name"
echo "Started persistent service $unit_name. Verify it again after the launcher exits:"
echo "  sudo systemctl status $unit_name --no-pager"
echo "  sudo systemctl show $unit_name --property=MainPID,ActiveState,SubState,Result"
echo "  sudo journalctl -u $unit_name -n 40 --no-pager"
echo 'These checks establish process liveness, not successful backup or deletion.'
