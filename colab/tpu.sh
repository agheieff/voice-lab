#!/bin/bash
# A TPU from Google Colab for vox.train_tpu; README.md beside this file tells the rest.
#   colab/tpu.sh up NAME [V6E1|V5E1|CPU] [SETS...]   takes a machine, brings code, labels and models, lets it fetch the rest
#   colab/tpu.sh waves NAME [SETS...]                sends the sound from here instead, where the line is fast enough
#   colab/tpu.sh code NAME                           sends the code again
#   colab/tpu.sh train NAME VOICE OPTIONS...         starts vox.train_tpu there; it goes on without this computer
#   colab/tpu.sh log NAME VOICE                      what it said last
#   colab/tpu.sh stop NAME VOICE                     lets it write its file and end
#   colab/tpu.sh home NAME VOICE [DIR]               brings its files here every quarter of an hour, compared by hash
#   colab/tpu.sh down NAME                           gives the machine back
set -euo pipefail
cd "$(dirname "$0")/.."
DATA=${VOX_DATA:-data}
OWN=${VOX_COLAB:-$HOME/.local/state/voice-lab}  # key, connection, logs
ALL=(it de fr es en ru ja ko zh vs m4)
do=${1:?up, waves, code, train, log, stop, home or down}; NAME=${2:?name of the machine}; shift 2

there() { ssh -F "$OWN/ssh_config" "$NAME" "$@"; }

code() { tar cf - --exclude=__pycache__ vox tests colab pyproject.toml | there 'mkdir -p /content/voice /content/logs && tar xf - -C /content/voice'; }

case $do in
up)
  kind=${1:-V6E1}; shift || true
  sets=("${@:-${ALL[@]}}")
  files=(models/voice2.pt models/reader.pt); for m in ${START:-}; do files+=("models/$m.pt"); done
  for s in "${sets[@]}"; do for f in "$DATA/sets/$s"/{clips.json,*.bin}; do files+=("${f#"$DATA/"}"); done; done
  for f in "${files[@]}"; do [ -f "$DATA/$f" ] || { echo "$DATA/$f is missing; no machine was taken"; exit 1; }; done
  [ ! -f "$DATA/models/cards.npz" ] || files+=(models/cards.npz)
  mkdir -p "$OWN"
  [ -f "$OWN/key" ] || ssh-keygen -q -t ed25519 -N '' -C '' -f "$OWN/key"
  # Colab allows one connection to a machine, so all commands share it. "cmd": a machine that is gone stays gone,
  # otherwise the client would take a new one in its place
  cat > "$OWN/ssh_config" <<END
Host *
  User root
  ProxyCommand colab ssh --proxy-mode --colab-internal-mode cmd -s %n -i $OWN/key
  IdentityFile $OWN/key
  IdentitiesOnly yes
  StrictHostKeyChecking no
  UserKnownHostsFile /dev/null
  LogLevel ERROR
  ControlMaster auto
  ControlPath $OWN/%n.ctl
  ControlPersist yes
  ServerAliveInterval 30
END
  trap 'echo "That went wrong. If $NAME is running (colab sessions), it costs until colab/tpu.sh down $NAME"' EXIT
  if [ "$kind" = CPU ]; then colab new -s "$NAME"; else colab new -s "$NAME" --tpu "$kind"; fi
  nohup setsid colab exec -s "$NAME" --timeout 0 -f colab/watch.py > "$OWN/$NAME.watch.log" 2>&1 < /dev/null &
  sleep 5
  code
  tar chf - -C "$DATA" "${files[@]}" | gzip -1 | there 'mkdir -p /content/data && tar xzf - -C /content/data'
  there "nohup setsid bash /content/voice/colab/setup.sh ${sets[*]} > /content/logs/setup.log 2>&1 < /dev/null &"
  trap - EXIT
  echo "$NAME works; colab/tpu.sh log $NAME setup"
  ;;
waves)
  bad=0
  for s in "${@:-${ALL[@]}}"; do  # it gets its name when it is whole, for a training takes what is there
    there "cat > /content/data/sets/$s/wave.sent" < "$DATA/sets/$s/wave.i16" || true
    sum=$(sha256sum < "$DATA/sets/$s/wave.i16")
    if there "cd /content/data/sets/$s && [ \"\$(sha256sum < wave.sent)\" = '$sum' ] && mv wave.sent wave.i16"; then
      echo "$s is there"
    else
      echo "$s arrived damaged"; bad=1
    fi
  done
  exit $bad
  ;;
code) code ;;
train)
  there "source /content/tpu.sh; cd /content/voice; export VOX_DATA=/content/data PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 \
    JAX_COMPILATION_CACHE_DIR=/content/jaxcache; export LD_PRELOAD=\$(ls /usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4 2>/dev/null); \
    nohup setsid python3 -W ignore -m vox.train_tpu $(printf '%q ' "$@") > /content/logs/$1.log 2> /content/logs/$1.err < /dev/null &"
  ;;
stop) there "pkill -o -f 'vox.train_tp[u] $1 '; while pgrep -f 'vox.train_tp[u] $1 ' > /dev/null; do sleep 1; done; tail -n 1 /content/logs/$1.log" ;;
log) there "tail -n 12 /content/logs/$1.log; grep -v '^[IW][0-9]' /content/logs/$1.err 2>/dev/null | tail -n 3" ;;
home)
  to=${2:-$DATA/models}; mkdir -p "$to"
  while :; do  # links on the machine, so that a file that is replaced meanwhile still arrives whole
    if want=$(there "mkdir -p /content/snap && cd /content/data/models && ln -f $1.pt $1.train.pt /content/snap/ &&
                     cd /content/snap && sha256sum $1.pt $1.train.pt"); then
      for f in "$1.pt" "$1.train.pt"; do there "cat /content/snap/$f" > "$to/$f.part" || true; done  # the sums tell
      if (cd "$to" && sed 's/$/.part/' <<< "$want" | sha256sum -c --quiet); then
        for f in "$1.pt" "$1.train.pt"; do mv "$to/$f.part" "$to/$f"; done
        echo "$(date +%T) $(there "tail -n 1 /content/logs/$1.log")"
      fi
    else
      echo "$(date +%T) $NAME does not answer, or has no $1.pt and $1.train.pt yet"
    fi
    sleep 900
  done
  ;;
down) ssh -F "$OWN/ssh_config" -O exit "$NAME" 2>/dev/null || true; colab stop -s "$NAME" ;;
esac
