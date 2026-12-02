"""make help の自動生成のテスト(TODO.md B7)。

Makefile と make/*.mk のターゲットは、内部用(INTERNAL)を除いて「## 説明」を持ち、make help に載ること。
"""
import glob
import os
import re
import shutil
import subprocess

import pytest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FILES = [os.path.join(REPO, "Makefile")] + sorted(glob.glob(os.path.join(REPO, "make", "*.mk")))
INTERNAL = {"gpu-check-%", "b2d-dirs"}          # 説明を付けない内部用ターゲット
RULE = re.compile(r"^([a-zA-Z0-9][a-zA-Z0-9_.%-]*)\s*:(?!=)(.*)$")


def _rules():
    out = []
    for f in FILES:
        for n, line in enumerate(open(f, encoding="utf-8"), 1):
            m = RULE.match(line.rstrip("\n"))
            if m and " " not in m.group(1):
                out.append((os.path.relpath(f, REPO), n, m.group(1), m.group(2)))
    return out


def test_every_target_has_a_description():
    # 依存だけを足す行(make/gpucheck.mk の「target: | gpu-check-x」)は、同じターゲットの本体に説明があればよい
    described = {t for _, _, t, rest in _rules() if "## " in rest}
    missing = sorted({(f, t) for f, _, t, _ in _rules() if t not in described and t not in INTERNAL})
    assert not missing, "make help に載らないターゲット(行末に ## 説明 を付ける): %s" % missing


@pytest.mark.skipif(shutil.which("make") is None, reason="make が無い")
def test_make_help_lists_all_described_targets():
    out = subprocess.run(["make", "--no-print-directory", "help"], cwd=REPO, capture_output=True,
                         text=True, check=True).stdout
    listed = set(re.findall(r"^  make (\S+)", out, flags=re.M))
    described = {t for _, _, t, rest in _rules() if "## " in rest}
    assert described <= listed, sorted(described - listed)
    filtered = subprocess.run(["make", "--no-print-directory", "help", "HELP_FILTER=^b2d-"], cwd=REPO,
                              capture_output=True, text=True, check=True).stdout
    assert set(re.findall(r"^  make (\S+)", filtered, flags=re.M)) == {t for t in described if t.startswith("b2d-")}
