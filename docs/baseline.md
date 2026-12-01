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
