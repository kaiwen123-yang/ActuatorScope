#!/usr/bin/env bash
# One D57 supervisor, with per-graph tmux jobs. Reads the original approved environment.
set -euo pipefail
umask 077
: "${RUN:?source the D57 project environment first}" "${CODE:?missing code directory}"
cd "$CODE"
export PYTHONPATH="$RUN/mj:$CODE:$CODE/tools:$CODE/tools/r36:$CODE/tools/r39"
export GIT_OPTIONAL_LOCKS=0 CODEX_HOOK=0
action="${1:-status}"
if (($#));then shift;fi
case "$action" in
 status|plan|verify)
     exec python -Bu tools/r39/mx_suite.py "$action" "$@";;
 run)
     name=as39-mx-suite
     if tmux has-session -t "=$name" 2>/dev/null;then echo "already active";exit 75;fi
     dest="$RUN/r39/abcnext"
     mkdir -p "$dest"
     job=$(mktemp "$dest/coordinator.XXXXXX")
     {
       printf '#!/usr/bin/env bash\nsource %q || exit 1\n' "$RUN/env.sh"
       printf 'export PYTHONPATH=%q GIT_OPTIONAL_LOCKS=0 CODEX_HOOK=0\n' "$PYTHONPATH"
       printf 'umask 077\nexec >%q 2>&1\n' "$job.log"
       printf 'python -Bu tools/r39/mx_suite.py run'
       if (($#));then printf ' %q' "$@";fi
       printf '\nrc=$?\necho "$rc" >%q\nexit "$rc"\n' "$job.exit"
     } >"$job"
     tmux new-session -d -s "$name" bash "$job"
     echo "$name $job";;
 *) echo "usage: bash tools/r39/mx_suite.sh status|plan|verify|run" >&2;exit 64;;
esac
