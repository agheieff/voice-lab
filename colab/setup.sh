#!/bin/bash
# On the machine, once the code and the labels are there: setup.sh SETS... It fetches the recordings and makes the sound
# of the sets from them. Hugging Face gives 3000 files in five minutes, so all eleven sets take an hour and a half.
set -e
cd /content/voice
export VOX_DATA=/content/data PYTHONUNBUFFERED=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0
# where the TPU is, only the notebook's own process is told
tr '\0' '\n' < "/proc/$(pgrep -f colab_kernel_launcher | head -1)/environ" | grep -E '^(TPU|VBAR|XRT|PJRT)_' |
  sed "s/=\(.*\)/='\1'/; s/^/export /" > /content/tpu.sh || true
python3 -c 'import soundfile, soxr' 2>/dev/null || pip install -q soundfile soxr
declare -A L=([it]=Italian [de]=German [fr]=French [es]=Spanish [en]=English [ru]=Russian [ja]=Japanese [ko]=Korean [zh]=Chinese)
bad=()
for s in "$@"; do
  case $s in vs) what=vocalset;; m4) what=m4singer;; *) what="gtsinger ${L[$s]}";; esac
  for turn in 1 2 3 4 5 6; do python3 -m vox.fetch $what && python3 -m vox.waves "$s" && continue 2; sleep 60; done
  bad+=("$s")
done
[ ${#bad[@]} = 0 ] || { echo "NOT ready, six times in vain: ${bad[*]}. colab/tpu.sh waves sends them"; exit 1; }
echo ready
