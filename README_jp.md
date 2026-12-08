# AD_env

[English](README.md)

E2E 自動運転プランナ（UniAD / VAD / SparseDrive / SparseDriveV2 / Hydra-NeXt）と追従制御（acados MPC / LQR / PID）を、
nuScenes の開ループ、NAVSIM、CARLA（Bench2Drive）の閉ループで評価するための Docker 環境。
上流のコードはサブモジュールのまま変更せず、このリポジトリ側のパッチと wrapper で動かす。

## 必要なもの

- Linux、NVIDIA GPU（RTX 3080 Ti 12 GB で動作確認。CARLA 閉ループは 12 GB では厳しい）
- apt 版の Docker と Docker Compose v2、NVIDIA Container Toolkit（[docs/environment-and-build.md](docs/environment-and-build.md) の 3 節）
- データ `${HOST_DATA_ROOT}`（既定 `/mnt/data`）と重み `${HOST_CKPT_DIR}`（既定 `/mnt/ckpts`）

## はじめかた

```bash
cp .env.example .env          # データ・重みの場所、GPU の割り当て（GPU_*）を書く
make help                     # ターゲットの一覧（見出しごと。HELP_FILTER=<正規表現> で絞り込み）
make gpu-status               # GPU の空き状況

# nuScenes mini で UniAD の開ループ評価（最短の動作確認）
make build-uniad2             # base → uniad2 イメージ
make eval-mini                # mini の準備 → uniad2 起動 → 開ループ評価

# 計画の書き出しと追従制御（replay / rollout）
make export-plan-uniad        # plans/uniad_plan.npz（GPU）
make cosim-uniad-lqr          # LQR で replay
make acados-gen cosim-uniad   # acados で replay
```

compose ファイルは `compose/` にある。直接使うときはリポジトリのルートで
`docker compose --project-directory . -f compose/docker-compose.yml -f compose/<x>.yml ...` とする
（`--project-directory .` が無いと相対パスが `compose/` 基準になる）。普段は Makefile のターゲット経由で使う。

## 構成

| 場所 | 中身 |
|---|---|
| `Makefile`, `make/*.mk` | ターゲット（`make help` に一覧） |
| `compose/` | `docker-compose.yml` と、系統ごとに重ねるファイル（`acados.yml`, `multimodel.yml`, `sparsedrive*.yml`, `b2dzoo.yml`） |
| `docker/` | `<name>.Dockerfile` と `.dockerignore`、イメージごとの補助ファイル |
| `src/control/` | 追従制御（`run_cosim.py`, `lqr_tracker.py`, `uniad_vad_acados_mpc.py`） |
| `src/adenv/` | 共通コード（参照軌道生成 `adenv.control`、plan.npz の検証 `adenv.plan_npz`） |
| `src/tools_cosim/` | 計画の書き出し・rollout・集計などのスクリプト |
| `src/tools_eval/` | 全系統の指標を 1 つの表にまとめる（`collect_metrics.py`） |
| `closedloop/` | CARLA 閉ループのエージェントと追従器（`trajectory_tracker.py`） |
| `scripts/` | データ準備、GPU チェックなどのスクリプト |
| `tests/`, `scripts/tests/`, `closedloop/tests/` | テスト（GPU・サブモジュール不要） |
| `docs/` | ドキュメント（下の表） |

## ドキュメント

| 文書 | 内容 |
|---|---|
| [AD_env_evaluation_map.md](AD_env_evaluation_map.md) | **全体像**: コンテナ構成とデータの流れ、開ループと閉ループ、compose と Makefile の対応、コマンド早見表、GPU の割り当て |
| [docs/environment-and-build.md](docs/environment-and-build.md) | 環境とビルドの設計: モデル × データの対応、共有データ、ホストの前提、ビルドのハマりどころ、バージョン固定 |
| [docs/README_docker_jp.md](docs/README_docker_jp.md)（[英語](docs/README_docker_en.md)） | UniAD を Docker で動かす手順（セットアップから推論まで） |
| [docs/README_b2dzoo.md](docs/README_b2dzoo.md) | CARLA 閉ループ（Bench2DriveZoo ベース、UniAD / VAD / Hydra-NeXt） |
| [docs/datadir.md](docs/datadir.md) | データディレクトリ（`$DATA_ROOT`）の中身のツリー |
| [docs/plan_npz_spec.md](docs/plan_npz_spec.md) | plan.npz（計画の受け渡しファイル）の仕様 |
| [docs/reference_diff.md](docs/reference_diff.md) | 参照軌道生成の決定事項と、共通化前の 4 実装の違い |
| [docs/baseline.md](docs/baseline.md) | 評価の基準値（開ループ、追従制御）と、replay / rollout の説明 |
| [docs/results_summary.md](docs/results_summary.md) | これまでの評価結果のまとめ（開ループ・追従・CARLA 閉ループ・停止線） |
| [docs/c4_traffic_rules.md](docs/c4_traffic_rules.md) | 交通規則（停止線・信号・速度制限）: ライブラリの比較、Lanelet2 の地図の作り方、ルート一覧、閉ループでの使い方 |
| [docs/metrics.md](docs/metrics.md) | 全系統の指標の表（`make collect-metrics` → `docs/metrics_table.csv`）の指標名と定義 |
| [runs/README.md](runs/README.md) | 評価結果（runs/）の置き方と比較の約束 |
| [AGENTS.md](AGENTS.md), [CLAUDE.md](CLAUDE.md), [TODO.md](TODO.md) | エージェント（Claude Code / Codex）向けの作業指示と作業リスト |
| [docs/legacy/](docs/legacy/) | 以前の README（ホストに venv を作る構築手順。[英語](docs/legacy/venv_setup_en.md) / [日本語](docs/legacy/venv_setup_jp.md)） |

## テスト

```bash
python -m pytest -q scripts/tests closedloop/tests tests/test_golden_plan_to_reference.py tests/test_plan_npz.py tests/test_make_help.py tests/test_collect_metrics.py tests/test_score_tracked.py tests/test_traffic_rules.py tests/test_traffic_rollout.py tests/test_traffic_runtime.py tests/test_lanelet2_routes.py
make check                     # Makefile.runs の check（runs/ 契約・video_eval）
```

CI（`.github/workflows/ci.yml`）は上の pytest に加えて、compose の検証、`make -n`、shellcheck、hadolint を CPU だけで回す。
