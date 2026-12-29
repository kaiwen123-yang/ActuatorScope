#!/usr/bin/env bash
# Controlled D57 only. Start after sourcing the existing env.sh; no completion deadline.
set -euo pipefail
umask 077
: "${RUN:?source env.sh first}" "${CODE:?missing project dir}"
export PYTHONPATH="$RUN/mj:$CODE:$CODE/tools:$CODE/tools/r36:$CODE/tools/r39"
export CODEX_HOOK=0 GIT_OPTIONAL_LOCKS=0
cd "$CODE"
graph="${1:?graph required}"
shift
[[ "$graph" =~ ^[a-z0-9_]+$ ]] && [[ -s "tools/r39/mx_$graph.py" ]] || exit 2
root="$RUN/r39/abcnext"
mkdir -p "$root"
name="as39-mx-$graph"
if tmux has-session -t "=$name" 2>/dev/null; then echo "already running $name";exit 75;fi
wrapper=$(mktemp "$root/$graph.wrapper.XXXXXX")
{
  echo '#!/usr/bin/env bash'
  printf 'source %q || exit 1\n' "$RUN/env.sh"
  printf 'export PYTHONPATH=%q CODEX_HOOK=0 GIT_OPTIONAL_LOCKS=0\n' "$PYTHONPATH"
  echo 'umask 077'
  printf 'exec >%q 2>&1\n' "$wrapper.log"
  printf 'nice -n 8 python -Bu tools/r39/mx_flow.py run %q' "$graph"
  if (($#)); then printf ' %q' "$@";fi
  printf '\nrc=$?\nprintf "%%s\\n" "$rc" >%q\nexit "$rc"\n' "$wrapper.exit"
} > "$wrapper"
tmux new-session -d -s "$name" bash "$wrapper"
printf '%s %s\n' "$name" "$wrapper"
