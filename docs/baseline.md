# 評価の基準値

## 許容範囲（リファクタリング前後の比較用）
| 指標 | 許容差 | 備考 |
|---|---|---|
| L2（開ループ） | ±0.02 m | mini は 2 シーンなので同コミット 2 回の幅も記録する |
| 衝突率 | ±0.05 % | |
| solve 率（acados） | 低下しないこと | |
| 飽和率 | ±1 % | |
| DS（CARLA） | ±3 | 乱数・交通で揺れる |

<!-- 以下、/run-eval が追記する -->

## A1 環境の事前確認 — 2026-12-01
- commit: c6ad4fc
- コマンド: `make gpu-status` / 各イメージで torch・CUDA・numpy・主要ライブラリの import 確認
- ログ: logs/agent/A1-envcheck-20261201-2138.log
- ホスト: RTX 3080 Ti 12288 MiB, driver 580.178.04, Docker 28.1.1, Compose v2.35.1
- `make gpu-status`: GPU0 空き 10314 / 12288 MiB、使用中は buildx_buildkit_cuda（idle）のみ → OK

| イメージ | Python | numpy | torch / CUDA | GPU | 主要ライブラリ |
|---|---|---|---|---|---|
| vad:latest | 3.8.10 | 1.19.5 | 1.9.1+cu111 / 11.1 | 使用可 | mmcv 1.4.0, mmdet 2.14.0, mmdet3d 0.17.1 |
| algengine:latest | 3.9.25 | 1.23.4 | 2.0.1+cu118 / 11.8 | 使用可 | mmcv 1.6.2, mmdet 2.25.3, mmdet3d 1.0.0rc6, casadi 3.7.2 |
| acados-mpc:latest | 3.10.22 | **2.2.6** | なし | — | acados_template, casadi 3.8.1 |

- `verify_env.py`: **未実行**。スクリプトがあるのは b2dzoo（b2d-zoo / b2d-hydranext）と sparsedrivev2 だけで、どちらのイメージもまだビルドされていない。
- 未ビルドのイメージ: uniad2（A2 の `make eval-mini` で必要）、sparsedrive、sparsedrivev2、b2dzoo、simengine、closedloop
- 注意: acados-mpc は numpy 2.x / Python 3.10。AGENTS.md の「コンテナ内コードは Python 3.8・numpy 1.x 互換」とずれている（A4/A5 の cosim 実行時に要確認）。

## A2 UniAD mini 開ループ — 2026-12-01
- commit: e2b37d7（+ 未コミットの Dockerfile.base.dockerignore / Dockerfile.uniad2.dockerignore。評価コードには影響なし）
- イメージ: uniad2:latest (fe3e7db70c22)
- コマンド: `make up-uniad2 eval-uniad-openloop`（cfg `projects/configs/stage2_e2e/base_e2e.py`, ckpt `ckpts/uniad_base_e2e.pth`, GPU 1）
  - `make eval-mini` は prepare-mini で失敗したため、準備済みデータを確認して prepare-mini を飛ばした（下の注意を参照）
- データ: v1.0-mini val（2 シーン / 81 サンプル）
- 指標（UniAD 定義）:

| | 0.5s | 1.0s | 1.5s | 2.0s | 2.5s | 3.0s |
|---|---|---|---|---|---|---|
| L2 (m) | 0.3794 | 0.8996 | 1.3972 | 1.5341 | 1.8930 | 2.3106 |
| obj_col | 0 | 0 | 0 | 0 | 0 | 0 |
| obj_box_col | 0 | 0 | 0.0123 | 0 | 0.0247 | 0 |

- 参考: 検出 mAP 0.2723 / NDS 0.2798、追跡 AMOTA 0.3650、drivable IoU 0.6215、lanes IoU 0.1732
- ログ: logs/agent/A2-eval-uniad-openloop.log（失敗した最初の試行: logs/agent/A2-eval-mini.log）
- 注意:
  - 1 回しか走らせていないため、同じコミットでの揺れ幅はまだ測っていない。
  - `prepare_mini_data.sh` のバグ: pkl のバージョンを `compose exec uniad2` で確認するが、そのときコンテナがまだ起動していないので `unknown` になり、既存の pkl を `_backup` に**移動しようとする**。今回は `/mnt/data/infos` が root 所有だったので mkdir で止まり、ファイルは変わっていない（タイムスタンプで確認）。直すまでは `make eval-mini` を使わないこと。
