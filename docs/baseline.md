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

## A3 VAD mini 開ループ — 2026-12-01
- commit: 442df07 + 未コミットの `tools_cosim/vad_test_safe.py` と Makefile の `VAD_TEST_SCRIPT`（このあとコミット）
- イメージ: vad:latest / ckpt: `VAD_base.pth`（公式 README の Google Drive から 2026-12-01 取得、sha256 先頭 4086547b921fee23）
- コマンド: `make eval-vad VAD_TEST_SCRIPT=tools_cosim/vad_test_safe.py`（cfg `projects/configs/VAD/VAD_base_stage_2.py`）
- データ: v1.0-mini val（2 シーン / 81 サンプル）
- 指標（VAD 定義の planning）:

| | 1s | 2s | 3s |
|---|---|---|---|
| L2 (m) | 0.7746 | 1.3310 | 2.0046 |
| obj_col | 0 | 0 | 0 |
| obj_box_col | 0 | 0.0036 | 0.0145 |

- motion: ADE/FDE/MR_car は NaN（mini val で car のマッチ数 cnt_ade_car = 0）。ADE_pedestrian 2.529, FDE_pedestrian 3.909
- 検出・地図の指標は**取れていない**: planning を表示したあと、地図評価が `ModuleNotFoundError: No module named 'similaritymeasures'` で落ちる（`map_utils/tpfp_chamfer.py`）。vad イメージにこの依存がない → Dockerfile.vad の修正が要る
- ログ: logs/agent/A3-eval-vad-2.log（1 回目の 0 除算での失敗: logs/agent/A3-eval-vad.log）
- 注意:
  - 上流の `evaluate` は mini では 0 除算で落ちるので、該当する 4 つの割り算だけを NaN にする wrapper（`tools_cosim/vad_test_safe.py`）を使った。planning の計算は上流のまま。
  - A2（UniAD）とは L2 の定義（時刻の取り方・平均の取り方）が違うので、数値をそのまま比べないこと。
  - 1 回目の実行で `prepare_data.sh vad` が `/mnt/data/infos/vad/vad_nuscenes_infos_temporal_{train,val}.pkl` を**作り直して上書きした**（22:15）。`_pkl_version` がコンテナ未起動だと `unknown` を返すため（`prepare_mini_data.sh` と同じバグ）。新しいファイルも v1.0-mini・81 サンプルで、バイト数は元と同じ。
  - 1 回しか走らせていない（揺れ幅は未計測）。

## A4 計画の書き出し + LQR 追従 — 2026-12-01
- commit: 1ece0a8 + Makefile.acados の変更（export-plan-vad から `--eval` を外した。このあとコミット）
- コマンド: `make export-plan-uniad` → `make export-plan-vad` → `make cosim-uniad-lqr` → `make cosim-vad-lqr` → `summarize_cosim.py /out`（N=20, Tf=3.0, wheelbase=2.9）
- データ: v1.0-mini val（2 シーン / 81 フレーム）
- plan.npz: どちらも `waypoints (81, 7, 2)`, `v`, `token`, `command`（先頭の点は原点）
- 指標（LQR, 制約 a ∈ [-4, 2] m/s², δ ∈ [-0.6, 0.6] rad。飽和 = 境界から 1e-6 以内）:

| plan | solve 率 | a 飽和 | (a=+2 / a=-4) | δ 飽和 | δ>0 / δ<0 | v 中央値 [m/s] |
|---|---|---|---|---|---|---|
| UniAD | 100% (81/81) | 55.6% | 37.0% / 18.5% | 84.0% | 8 / 73 | 4.35 |
| VAD | 100% (81/81) | 69.1% | 50.6% / 18.5% | 72.8% | 67 / 14 | 4.29 |

- ログ: logs/agent/A4-*.log、表は logs/agent/A4-summary.md
- 出力: /mnt/data/cosim/plans/{uniad,vad}_plan.npz、/mnt/data/cosim/control/{uniad,vad}_control_trace_lqr.csv
  - 上書き前の uniad_plan.npz（11/30）と uniad_control_trace.csv は logs/agent/A4-backup/ にコピーしてある
- 注意（要調査。A4 では直していない）:
  - **δ の飽和率が 73〜84% と高すぎる**。a も過半数のフレームで飽和。summarize_cosim の |a| p95 = 4.00、|δ| p95 = 0.600 は制約値そのもの。
  - **同じシーンで UniAD はほぼ右（δ<0 が 73/81）、VAD はほぼ左（δ>0 が 67/81）に切っている**。どちらかの計画の横方向（Y）の符号が制御側の規約（X 前方・Y 左）と逆の可能性が高い。B5（plan.npz 仕様）・C2 の前に extract_plan.py の座標変換を確認する必要がある。
  - export-plan-vad は `--eval bbox` を付けていたため、mini では pkl を書いた後に評価が落ち（0 除算、similaritymeasures 不足）、計画が書き出されなかった。書き出しに評価は要らないので外した。

## A5 acados 追従との比較 — 2026-12-02
- commit: eae7840 + Dockerfile.acados / Dockerfile.acados.dockerignore / Makefile.acados の変更（このあとコミット）
- イメージ: acados-mpc:latest（t_renderer v0.0.34 を入れて再ビルド）。CasADi 3.8.1 は acados v0.4.0 の公式サポート外という警告が出る（動作はした）
- コマンド:
  - replay: `make cosim-uniad` / `make cosim-vad`（acados, N=20, Tf=3.0, wheelbase=2.9）。LQR は A4 の `*_control_trace_lqr.csv`
  - rollout: `rollout_tracking.py --controller {lqr,acados} --plan /data/plans/{uniad,vad}_plan.npz --wheelbase 2.9`（既定: dt_wp 0.5 s, dt_ctrl 0.1 s, N=20, Tf=2.0）
- データ: v1.0-mini val（81 フレーム）。A4 と同じ plan.npz

**replay**（各フレームの最初の入力。飽和 = 境界から 1e-6 以内）

| plan | 制御器 | solve 率 | a 飽和 | δ 飽和 | δ>0 / δ<0 |
|---|---|---|---|---|---|
| UniAD | acados | 100% | 65.4% | 77.8% | 34 / 46 |
| UniAD | LQR | 100% | 55.6% | 84.0% | 8 / 73 |
| VAD | acados | 100% | 81.5% | 82.7% | 42 / 38 |
| VAD | LQR | 100% | 69.1% | 72.8% | 67 / 14 |

**rollout**（計画の全区間を追従器で走らせた結果）

| plan | 制御器 | err_max 平均 [m] | err_max p95 [m] | 失敗率 | δ 飽和 |
|---|---|---|---|---|---|
| UniAD | acados | 0.514 | 2.709 | 0% | 16.83% |
| UniAD | LQR | 1.170 | 6.112 | 0% | 20.62% |
| VAD | acados | 0.039 | 0.082 | 0% | 3.37% |
| VAD | LQR | 0.023 | 0.055 | 0% | 3.25% |

- ログ: logs/agent/A5-*.log、表は logs/agent/A5-summary.md
- 出力: /mnt/data/cosim/control/{uniad,vad}_control_trace.csv（acados）、{uniad,vad}_tracked_{lqr,acados}.{npz,csv}
- 注意:
  - UniAD の計画は追従しにくい: acados で誤差が LQR の半分以下（平均 0.51 m vs 1.17 m）だが、p95 は 2.7 m 残る。VAD の計画はどちらでも数 cm で追従でき、LQR のほうがわずかに小さい。
  - replay の飽和率は両制御器とも 55〜84% と高いが、rollout では δ 飽和が 3〜21% に下がる。replay は各フレームの初期状態から 1 手だけ解くので、初期状態の想定（速度・向き）と計画が合わず大きな入力が出ている可能性がある。
  - **A4 の「計画の Y 符号が逆かもしれない」という見立ては弱まった**: 同じ計画でも acados では δ の符号がほぼ半々（UniAD 34/46、VAD 42/38）で、LQR だけが偏っている。rollout でも VAD は数 cm で追従できている。偏りは計画の座標ではなく、LQR の replay 1 手目の性質かもしれない。extract_plan.py の座標変換の確認は引き続き必要。
  - 修正したバグ: (1) acados イメージに t_renderer がなく、`acados-gen` が「ダウンロードしますか y/N?」で約 1 時間止まっていた → Dockerfile.acados で入れるようにした。(2) `cosim-uniad` / `cosim-vad` が `--controller` を渡しておらず、`run_cosim.py` の既定の LQR で動いていた（11/30 の uniad_control_trace.csv も LQR だった可能性が高い）→ `--controller acados` を追加。
