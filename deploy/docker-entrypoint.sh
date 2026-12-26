#!/bin/sh
# Container entrypoint. Arguments are a vlsr command (`ui`, `design my_design.yaml`, `mcp`, `doctor`, ...) or any
# program in the image (`bash`, `python`). With no arguments, or `ui`, the workbench listens on $HOST:$PORT
# (0.0.0.0:8000 by default) and does not try to open a browser inside the container.
set -e
[ "$#" -eq 0 ] && set -- ui
[ "$1" = "vlsr" ] && shift
if [ "$1" = "ui" ]; then
  shift
  case " $* " in *" --host"*) ;; *) set -- --host "${HOST:-0.0.0.0}" "$@" ;; esac
  case " $* " in *" --port"*) ;; *) set -- --port "${PORT:-8000}" "$@" ;; esac
  case " $* " in *" --no-browser "*) ;; *) set -- "$@" --no-browser ;; esac
  exec vlsr ui "$@"
fi
case "$1" in
  -*|run|roofline|circuit|follow|layer|memory|traffic|bundle|compare|rack|sweep|pareto|calibrate|design|batch|doctor|cache|mcp)
    exec vlsr "$@"
    ;;
esac
if command -v "$1" >/dev/null 2>&1; then
  exec "$@"
fi
exec vlsr "$@"
