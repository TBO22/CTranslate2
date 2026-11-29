#!/bin/bash
set -euo pipefail
mkdir -p apt-probe/lists/partial
apt-get --version > apt-probe/version.txt
printf 'deb http://127.0.0.1:9/ubuntu jammy main\n' > apt-probe/broken.list
options=(-o "Dir::Etc::sourcelist=$PWD/apt-probe/broken.list"
         -o Dir::Etc::sourceparts=- -o "Dir::State::lists=$PWD/apt-probe/lists"
         -o Acquire::Retries=0 -o Acquire::http::Timeout=1)
legacy=0
apt-get "${options[@]}" update > apt-probe/legacy.log 2>&1 || legacy=$?
strict=0
apt-get "${options[@]}" update --error-on=any > apt-probe/strict.log 2>&1 || strict=$?
printf 'legacy=%s strict=%s\n' "$legacy" "$strict" | tee apt-probe/result.txt
test "$legacy" -eq 0
test "$strict" -eq 100
for attempt in 1 2 3; do
    apt-get update --error-on=any > apt-probe/healthy.log 2>&1 && break
    [ "$attempt" -lt 3 ] || exit 1
    rm -rf /var/lib/apt/lists/*
    sleep 30
done
apt-get --simulate install --no-install-recommends openmpi-bin > apt-probe/package.log
echo 'Healthy indexes resolve openmpi-bin' | tee -a apt-probe/result.txt
