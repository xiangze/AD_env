#!/usr/bin/env bash
# Fetch the pinned external dependencies listed in external/lock.json.
#   external/Lanelet2/          source checkout at the pinned commit (reference; not built)
#   external/wheels/<wheel>     the PyPI wheel, sha256-checked
#   external/site/lanelet2*     the wheel unpacked; mounted into the CARLA containers and put on PYTHONPATH
# Idempotent. Needs git, python3 and network access (pip download).
set -euo pipefail
cd "$(dirname "$0")/.."
lock=external/lock.json
get() { python3 -c "import json,sys;d=json.load(open('$lock'));print(eval('d'+sys.argv[1]))" "$1"; }

repo=$(get "['lanelet2']['repo']")
commit=$(get "['lanelet2']['commit']")
wheel=$(get "['lanelet2']['wheel']['name']")
version=$(get "['lanelet2']['wheel']['version']")
platform=$(get "['lanelet2']['wheel']['platform']")
sha=$(get "['lanelet2']['wheel']['sha256']")

if [ ! -d external/Lanelet2/.git ]; then
  git clone -q "$repo" external/Lanelet2
fi
git -C external/Lanelet2 fetch -q origin
git -C external/Lanelet2 checkout -q "$commit"
echo "Lanelet2 source: $(git -C external/Lanelet2 rev-parse HEAD)"

mkdir -p external/wheels
if [ ! -f "external/wheels/$wheel" ]; then
  python3 -m pip download -q --no-deps --only-binary=:all: \
    --python-version 3.8 --platform "$platform" \
    "lanelet2==$version" -d external/wheels
fi
echo "$sha  external/wheels/$wheel" | sha256sum -c -

rm -rf external/site && mkdir -p external/site
python3 -m zipfile -e "external/wheels/$wheel" external/site
echo "unpacked to external/site"
