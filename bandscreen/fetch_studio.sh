#!/bin/bash
# Download the Studio soft-loss ink model (PHerc0211 First Letters winner; code MIT, weights CC BY-NC 4.0) and check it.
#   fetch_studio.sh <dir>
# Writes <dir>/hf/{inference.py,model.py} (priyankaranke/vesuvius-studio-multiscroll-cpt at 235e3be, used unchanged) and
# <dir>/studio-softloss-20261023-ema.safetensors (release studio-softloss-20261023, 893 MB). Checks sha256 of all three;
# skips files that are present and correct. Needs curl and sha256sum.
set -euo pipefail
D=${1:?dir}; mkdir -p $D/hf
REPO=https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt
RAW=https://raw.githubusercontent.com/priyankaranke/vesuvius-studio-multiscroll-cpt/235e3be/studio-multiscroll-cpt-20261023/hf
get() {  # get <url> <path> <sha256>
  if [ -f "$2" ] && echo "$3  $2" | sha256sum -c --status; then echo "ok $2"; return; fi
  curl -fL --retry 3 -o "$2.part" "$1" && mv "$2.part" "$2"
  echo "$3  $2" | sha256sum -c || { echo "sha256 mismatch: $2"; exit 2; }
}
get $RAW/inference.py $D/hf/inference.py 09752cf7aa0b682c6ca9a46e41bf1f9f279e30d74d35eaab8fc0311504223ec0
get $RAW/model.py $D/hf/model.py efbb390b6208c480fa8e8681137690b7df897c3e406956b9e804fa66645316d7
get $REPO/releases/download/studio-softloss-20261023/studio-softloss-20261023-ema.safetensors \
    $D/studio-softloss-20261023-ema.safetensors 96b326286e38de99047f7cab36170c53749a18d5f43e5fde0c7c20f2980b0e90
