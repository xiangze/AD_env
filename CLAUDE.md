@AGENTS.md

## Claude Code 向けの補足

- 作業の最初に `make check` を一度流し、壊れていない状態から始める。終わる前にもう一度流す。
- 数分を超えるコマンド（`make smoke-gpu`, `make run-b2d`, イメージのビルド）はバックグラウンドで実行し、
  終了コードと `runs/<id>/compare.json` で結果を確認する。途中のログを逐一読み上げない。
- 結果の報告は「run のパス・compare の verdict・回帰した指標」の 3 点を先に書く。
- `runs/baselines/` の更新、submodule の SHA 変更、イメージの push は、ユーザーの明示的な指示がない限り行わない。
- `make -n` は `$(MAKE)` を含む行を実際に実行する（GNU make の仕様）。`run-b2d` の確認には使わない。
