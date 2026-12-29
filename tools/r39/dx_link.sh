#!/usr/bin/env bash
# Finite tmux chain only. Inputs are graph names already launched in this workspace.
set -euo pipefail
: "${RUN:?source env.sh}" "${CODE:?existing controlled checkout}"
prev=${1:?launched graph}; next=${2:?downstream graph}; shift 2
[[ $prev =~ ^[a-z0-9_]+$ && $next =~ ^[a-z0-9_]+$ ]] && [[ -f "$CODE/tools/r39/mx_$next.py" ]] || exit 2
cd "$CODE"
umask 077
root="$RUN/r39/abcnext"
list=("$root/$prev.wrapper."??????)
[[ ${#list[@]} == 1 && -f ${list[0]} ]] || { echo "expected one predecessor wrapper";exit 2; }
name="as39-dxlink-$next"
if tmux has-session -t "=$name" 2>/dev/null || [[ -d "$root/$next" ]];then exit 75;fi
waiter=$(mktemp "$root/link.$next.XXXXXX")
{
  echo '#!/usr/bin/env bash'
  printf 'exec >%q 2>&1\n' "$waiter.log"
  printf 'trap '\''rc=$?; echo "$rc" >%q'\'' EXIT\n' "$waiter.exit"
  printf 'set -eu\nsource %q\n' "$RUN/env.sh"
  printf 'file=%q; session=%q; graph=%q\n' "${list[0]}.exit" "as39-mx-$prev" "$prev"
  echo 'while [[ ! -s $file ]];do tmux has-session -t "=$session" 2>/dev/null || [[ -s $file ]] || exit 74; sleep 4; done'
  echo '[[ $(cat "$file") == 0 ]] || exit 73'
  echo 'export PYTHONPATH="$RUN/mj:$CODE:$CODE/tools:$CODE/tools/r36:$CODE/tools/r39"'
  echo 'python -B tools/r39/mx_flow.py verify "$graph"'
  printf 'bash tools/r39/mx_tmux.sh %q' "$next"
  if (($#)); then printf ' %q' "$@";fi
  echo
} > "$waiter"
tmux new-session -d -s "$name" bash "$waiter"
echo "$name $waiter"
