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

## replay と rollout の説明（A4・A5 共通）

追従制御の評価には 2 種類ある。どちらも同じ `plan.npz`（各フレームの将来軌道 7 点。先頭が自車の現在位置 (0,0)、0.5 s 刻みで 3 s 先まで。座標は X 前方・Y 左 [m]）を入力にする。

### replay（`run_cosim.py`。`make cosim-*`）
- **やること:** フレームごとに追従器（acados か LQR）を **1 回だけ** 解き、その解の **最初の入力 `[a, δ]` だけ** を CSV に書く。
- **手順（フレームごと）:**
  1. 計画の 7 点を 0〜Tf（3.0 s）に線形補間し、N+1 = 21 点の参照 `[X, Y, ψ, v]` を作る。ψ と v は隣の点との差分から求め、参照の先頭の速度だけは計画の `v`（現在速度）にする。
  2. 状態を `[X, Y, ψ, v] = [0, 0, 0, v_frame]` にする（計画と同じ座標系）。
  3. 追従器を解き、最初の入力を記録する。状態は次のフレームに持ち越さない。
- **出力:** `frame, a_mps2, delta_rad, solver_status, controller`
- **見るもの:** solve 率、`|a|`・`|δ|` の p95、飽和率。「この計画に対して、制御器が最初にどれだけ強い入力を出すか」の 1 手目だけを見ている。
- **制御器による違い:** LQR は参照の先頭で線形化した 1 本のゲインで、初期誤差 `x0 - ref[0]` だけから入力を決める。状態は原点・計画の速度から始めるので、位置と速度の誤差は 0 で、残るのは向きの誤差（参照の先頭の ψ と 0 の差）だけになる。そのため LQR の `a` はほぼ 0 になる。acados は 3 s 先までの参照全体を見て最適化するので、先の速度変化に合わせて `a` も出す。
- **注意:** 計画の最初の区間の向きが 0 からずれていると、最初の 1 手で大きく切るので δ は飽和しやすい。replay の飽和率は rollout より高く出る。

### rollout（`tools_cosim/rollout_tracking.py`）
- **やること:** フレームごとに、計画の **全区間（3 s）を追従器で実際に走らせ**、走った軌跡と計画のずれを測る。フレームごとに独立した短い閉ループ。
- **手順（フレームごと）:**
  1. 状態を `[0, 0, 0, v_frame]` にする。
  2. 0.1 s ごとに、現在時刻から 2 s 先（Tf=2.0, N=20）までの参照を計画から切り出し、追従器を解き直して最初の入力を使う（MPC と同じ「解く → 1 手だけ使う」の繰り返し）。計画の終点より先は、最後の区間の速度で外挿する。
  3. 入力を制約内に切り詰め、運動学的自転車モデル（ホイールベース 2.9 m）で 0.1 s 進める（5 分割で積分。速度は 0 未満にしない）。
  4. 0.5 s ごと（計画点と同じ時刻）の位置を計画点と比べる。
- **出力:** `token, err_max_m, err_mean_m, err_final_m, fail_rate, sat_delta, sat_accel`（フレームごと）と npz（走った軌跡と計画の姿勢）
- **見るもの:**
  - `err_max`: そのフレームでの計画点との距離の最大値。表には 81 フレームの平均と p95 を出す。
  - 失敗率: ソルバが失敗した、または例外を出したステップの割合（例外のときは入力 0 で進める）。
  - δ 飽和: `|δ| ≥ 0.99 × 0.6 rad` になったステップの割合。
- **意味:** 「この計画は、車両モデルで実際に追従できる軌道か」。誤差が小さいほど、追従しやすい（滑らかで、曲がり方・速度変化が車両の制約内の）計画。

### 2 つの違い

| | replay | rollout |
|---|---|---|
| 1 フレームで解く回数 | 1 回 | 30 回（0.1 s × 3 s） |
| 記録するもの | 最初の入力だけ | 走った軌跡と計画との誤差 |
| 初期状態 | `[0, 0, 0, v_frame]` | `[0, 0, 0, v_frame]` |
| 追従器の予測時間 | 3.0 s（N=20） | 2.0 s（N=20） |
| 飽和の判定 | 境界から 1e-6 以内（集計スクリプト） | 境界の 99% 以上（スクリプト内） |

飽和の判定が違うので、replay と rollout の飽和率をそのまま比べないこと。

### replay の修正履歴（2026-12-02, 9a92fc6）
以前の `run_cosim.py` は、状態を最初のフレームでだけ `[0, 0, 0, v]` にし、以後は記録した入力で `dt = Tf/N = 0.15 s` 進めて次のフレームに持ち越していた。計画は毎フレーム自車位置が原点の座標で書かれているので、2 フレーム目以降は状態と参照の座標がずれ、そのずれを戻そうとして入力が飽和していた（フレーム間隔 0.5 s とも合っておらず、シーンの切れ目でもリセットされなかった）。毎フレーム状態を初期化するように直し、A4・A5 の replay を取り直した。修正前の数値はこの節の下の各項目に残してある。

## A4 計画の書き出し + LQR 追従 — 2026-12-01（replay は 2026-12-02 に取り直し）
- commit: 計画の書き出しは eae7840、replay の取り直しは 9a92fc6（run_cosim.py の状態持ち越しを修正）
- コマンド: `make export-plan-uniad` → `make export-plan-vad` → `make cosim-uniad-lqr` → `make cosim-vad-lqr` → `summarize_cosim.py /out`（N=20, Tf=3.0, wheelbase=2.9）
- データ: v1.0-mini val（2 シーン / 81 フレーム）
- plan.npz: どちらも `waypoints (81, 7, 2)`, `v`, `token`, `command`（先頭の点は原点）。v の中央値は UniAD 4.35 m/s、VAD 4.29 m/s
- 指標（LQR の replay。制約 a ∈ [-4, 2] m/s², δ ∈ [-0.6, 0.6] rad。飽和 = 境界から 1e-6 以内）:

| plan | solve 率 | \|a\| p95 | \|δ\| p95 | a 飽和 | δ 飽和 | δ>0 / δ<0 |
|---|---|---|---|---|---|---|
| UniAD | 100% (81/81) | 0.00 | 0.600 | 0.0% | 37.0% | 59 / 22 |
| VAD | 100% (81/81) | 0.00 | 0.600 | 0.0% | 14.8% | 46 / 35 |

- 修正前（状態を持ち越していたとき）: UniAD は a 飽和 55.6%・δ 飽和 84.0%・δ>0/δ<0 = 8/73、VAD は 69.1%・72.8%・67/14
- ログ: logs/agent/A4-*.log（書き出し）、logs/agent/fix-replay-*.log（replay の取り直し）。表は logs/agent/fix-replay-summary.md
- 出力: /mnt/data/cosim/plans/{uniad,vad}_plan.npz、/mnt/data/cosim/control/{uniad,vad}_control_trace_lqr.csv
  - 上書き前の uniad_plan.npz（11/30）と uniad_control_trace.csv は logs/agent/A4-backup/ にコピーしてある
- 注意:
  - 修正前に見えた「飽和率が高すぎる」「UniAD は右、VAD は左に偏る」は、どちらも replay の状態持ち越しが原因だった。修正後は UniAD も VAD も左寄りで、符号はそろっている。**計画の Y 符号が逆という見立ては否定された**（rollout で VAD が数 cm で追従できることとも合う）。
  - δ 飽和はまだ 15〜37% ある。計画の最初の区間の向きが 0 からずれているフレームで、最初の 1 手を大きく切るため（上の「replay」の注意を参照）。
  - export-plan-vad は `--eval bbox` を付けていたため、mini では pkl を書いた後に評価が落ち（0 除算、similaritymeasures 不足）、計画が書き出されなかった。書き出しに評価は要らないので外した。

## A5 acados 追従との比較 — 2026-12-02（replay は run_cosim.py 修正後に取り直し）
- commit: 2aefbc5（acados イメージ・Makefile の修正）、replay の取り直しは 9a92fc6
- イメージ: acados-mpc:latest（t_renderer v0.0.34 を入れて再ビルド。9a92fc6 の run_cosim.py で再ビルド）。CasADi 3.8.1 は acados v0.4.0 の公式サポート外という警告が出る（動作はした）
- コマンド:
  - replay: `make cosim-uniad` / `make cosim-vad`（acados）、`make cosim-uniad-lqr` / `make cosim-vad-lqr`（LQR）。N=20, Tf=3.0, wheelbase=2.9
  - rollout: `rollout_tracking.py --controller {lqr,acados} --plan /data/plans/{uniad,vad}_plan.npz --wheelbase 2.9`（既定: dt_wp 0.5 s, dt_ctrl 0.1 s, N=20, Tf=2.0）
- データ: v1.0-mini val（81 フレーム）。A4 と同じ plan.npz

**replay**（各フレームの最初の入力。飽和 = 境界から 1e-6 以内）

| plan | 制御器 | solve 率 | \|a\| p95 | \|δ\| p95 | a 飽和 | δ 飽和 | δ>0 / δ<0 |
|---|---|---|---|---|---|---|---|
| UniAD | acados | 100% | 3.80 | 0.600 | 4.9% | 32.1% | 58 / 22 |
| UniAD | LQR | 100% | 0.00 | 0.600 | 0.0% | 37.0% | 59 / 22 |
| VAD | acados | 100% | 0.33 | 0.600 | 0.0% | 18.5% | 47 / 33 |
| VAD | LQR | 100% | 0.00 | 0.600 | 0.0% | 14.8% | 46 / 35 |

- 修正前（状態を持ち越していたとき）の acados: UniAD は a 飽和 65.4%・δ 飽和 77.8%・δ>0/δ<0 = 34/46、VAD は 81.5%・82.7%・42/38

**rollout**（計画の全区間を追従器で走らせた結果。run_cosim.py を使わないので修正の影響なし）

| plan | 制御器 | err_max 平均 [m] | err_max p95 [m] | 失敗率 | δ 飽和 |
|---|---|---|---|---|---|
| UniAD | acados | 0.514 | 2.709 | 0% | 16.83% |
| UniAD | LQR | 1.170 | 6.112 | 0% | 20.62% |
| VAD | acados | 0.039 | 0.082 | 0% | 3.37% |
| VAD | LQR | 0.023 | 0.055 | 0% | 3.25% |

- ログ: logs/agent/A5-*.log（rollout）、logs/agent/fix-replay-*.log（replay の取り直し）。表は logs/agent/A5-summary.md と logs/agent/fix-replay-summary.md
- 出力: /mnt/data/cosim/control/{uniad,vad}_control_trace.csv（acados）、{uniad,vad}_tracked_{lqr,acados}.{npz,csv}
- 注意:
  - replay では、acados と LQR の操舵の向きはほぼ同じ（UniAD 58/22 と 59/22、VAD 47/33 と 46/35）。違いは `a`: LQR は初期誤差だけを見るので `a` がほぼ 0、acados は先の速度変化に合わせて加減速する（UniAD で |a| p95 3.80）。
  - UniAD の計画は追従しにくい: rollout で acados の誤差は LQR の半分以下（平均 0.51 m vs 1.17 m）だが、p95 は 2.7 m 残る。VAD の計画はどちらでも数 cm で追従でき、LQR のほうがわずかに小さい。
  - 修正したバグ: (1) acados イメージに t_renderer がなく、`acados-gen` が「ダウンロードしますか y/N?」で約 1 時間止まっていた → Dockerfile.acados で入れるようにした。(2) `cosim-uniad` / `cosim-vad` が `--controller` を渡しておらず、`run_cosim.py` の既定の LQR で動いていた（11/30 の uniad_control_trace.csv も LQR だった可能性が高い）→ `--controller acados` を追加。(3) replay の状態持ち越し（上の「replay の修正履歴」）。

## B4 参照軌道生成の共通化（adenv/control）後の取り直し — 2026-12-02
- commit: 1a1668b（4 実装が `adenv.control.plan_reference` を呼ぶようにした。挙動は docs/reference_diff.md の「決定」）
- イメージ: acados-mpc:latest（adenv/ を COPY して再ビルド）
- コマンド: A4・A5 と同じ（`make cosim-{uniad,vad}-lqr` / `make cosim-{uniad,vad}`、`rollout_tracking.py --controller {lqr,acados}`）
- 比較の元: 取り直す直前の出力（logs/agent/B4-before/。9a92fc6 での A4・A5 の値）

**replay**

| plan | 制御器 | 変わったフレーム | 備考 |
|---|---|---|---|
| UniAD | LQR | 0 / 81（差 ≤ 1e-14） | **A4 と一致** |
| VAD | LQR | 0 / 81（差 ≤ 1e-14） | **A4 と一致** |
| UniAD | acados | 0 / 81 | |
| VAD | acados | 18 / 81（フレーム 14〜31） | δ 飽和 18.5% → 14.8%、\|a\| p95 0.33 → 0.26 |

- VAD acados の 14〜16 は計画がほぼ止まる（区間速度 < 0.05 m/s）フレームで、以前は止まりかけの小さな動きから求めた ψ が最大 2.9 rad 振れていた。今は直前の向きを保つ（決定どおり）。
- 17〜31 は参照が同じ（Δψ = 0）なのに入力が変わる。acados は `SQP_RTI`（1 回の反復）で前フレームの解から温めて解くので、14〜16 の変化が後ろのフレームに伝わる。replay の acados の値は、それより前のフレームの結果にも依存する。

**rollout**

| plan | 制御器 | err_max 平均 [m]（前 → 後） | err_max p95 [m]（前 → 後） | 失敗率（前 → 後） | δ 飽和（前 → 後） |
|---|---|---|---|---|---|
| UniAD | acados | 0.514 → 0.514 | 2.709 → 2.709 | 0% → 0% | 16.83% → 16.83% |
| UniAD | LQR | 1.170 → 1.154 | 6.112 → 6.085 | 0% → 0% | 20.62% → 20.41% |
| VAD | acados | 0.039 → 0.039 | 0.082 → 0.082 | 0% → 0% | 3.37% → 3.37% |
| VAD | LQR | 0.023 → 0.014 | 0.055 → 0.043 | **0% → 0.37%** | 3.25% → 3.17% |

- acados は変わらない。LQR は `v[0]` を現在速度で上書きするようになったため、ほぼ全フレームで少し変わった（LQR は参照の先頭 `ref[0]` との誤差だけを見るので、速度の誤差が 0 になった）。
- **VAD LQR の失敗（フレーム 14・15）:** 計画が止まる場面で、rollout 中に自車が完全に止まる（v = 0）。参照の `v[0]` も 0 になり、LQR が v = 0 で線形化するとステアの効きが 0 になって離散 Riccati 方程式が解けない（`LinAlgError`）。以前は `v[0]` が計画の小さな正の速度だったので解けていた。`v[0]` の決定と LQR の性質（停止中は線形化できない）の組み合わせで、参照生成の誤りではない。CARLA 閉ループの TrajectoryTracker は 1 m/s 未満で PID に切り替えるので影響しない。
- ログ: logs/agent/B4-*.log

## A2・A3 の取り直し（新しいイメージ）— 2026-12-02
- 理由: B6 で uniad2 / vad を作り直し、:latest を新しいイメージにした（人間の判断）。
- commit: 32468b6（B8 の後）
- イメージ: uniad2:latest b1f780895b7c、vad:latest d9807a233409（評価に使ったコンテナのイメージ ID を確認済み）
- コマンド: `make eval-mini`（prepare-mini は修正済みなので今回はそのまま使えた。info は読み飛ばし）、`make eval-vad VAD_TEST_SCRIPT=tools_cosim/vad_test_safe.py`
- データ: v1.0-mini val（2 シーン / 81 サンプル）

**A2 UniAD**（UniAD 定義）

| | 0.5s | 1.0s | 1.5s | 2.0s | 2.5s | 3.0s |
|---|---|---|---|---|---|---|
| L2 (m) | 0.3794 | 0.8996 | 1.3972 | 1.5339 | 1.8930 | 2.3100 |
| obj_col | 0 | 0 | 0 | 0 | 0 | 0 |
| obj_box_col | 0 | 0 | 0.0123 | 0 | 0.0247 | 0 |

- 前回（fe3e7db70c22）との差: L2@2.0s 1.5341 → 1.5339、L2@3.0s 2.3106 → 2.3100（許容範囲 ±0.02 m の内）。ほかの L2、衝突率、検出 mAP 0.2723 / NDS 0.2798、AMOTA 0.3650 は同じ。

**A3 VAD**（VAD 定義の planning）

| | 1s | 2s | 3s |
|---|---|---|---|
| L2 (m) | 0.7746 | 1.3310 | 2.0046 |
| obj_col | 0 | 0 | 0 |
| obj_box_col | 0 | 0.0036 | 0.0145 |

- 前回（abb518152710）と全桁同じ。終了コードは 2: planning を表示したあと、地図評価が `similaritymeasures` 不足で落ちる（前回と同じ。vad イメージの既知の問題）。
- ログ: logs/agent/rebase-A2-eval-mini.log、logs/agent/rebase-A3-eval-vad.log

## A6 CARLA 閉ループのスモーク（uniad_tiny、dev10、pid / lqr）— 2026-12-03
- commit: a5f1bae（agent/A6-carla-smoke）。イメージ b2dzoo:latest 2cc1429aabee、CARLA 0.9.15（Epic）
- コマンド: `make b2d-eval ALGO=uniad_tiny ROUTES=dev10 CONTROLLER={pid,lqr} TAG=uniad_tiny_{pid,lqr}_dev10_epic3` → `make b2d-compare`
  - 既定で `B2D_ALLOC_CONF=max_split_size_mb:64`、`B2D_BACKBONE_CHUNK=2`（run_info.txt に記録）。縦方向は両方とも PID（`B2D_LONGITUDINAL=pid`）
- 結果: /mnt/data/b2d_eval/uniad_tiny_{pid,lqr}_dev10_epic3/summary.json、比較表 /mnt/data/b2d_eval/compare.md。ログ logs/agent/A6-eval-{pid,lqr}.log

| 制御器 | DS | SR | 完走 | 衝突（車 / 歩行者 / 構造物） | 車線外 | ルート逸脱 | 停止標識 | efficiency | smoothness |
|---|---|---|---|---|---|---|---|---|---|
| pid | **48.82** | 0 % | 7 / 10 | 6 / 1 / 0 | 2 | 0 | 1 | 99.87 | 0.357 |
| lqr | **23.86** | 0 % | 3 / 10 | 10 / 1 / 10 | 7 | 2 | 0 | 93.12 | 0.450 |

- GPU 使用量の最大（pid と lqr を通した値。表の vram_peak_mib は両方にこの値を入れた）: **11904 MiB / 12288 MiB**（デスクトップ約 0.6 GB を含む `nvidia-smi` の値。2 秒ごと 14442 点、logs/agent/A6-vram-epic3.txt）。余裕は約 380 MiB。

ルートごと（完走率 % / ルートのスコア）:

| ルート | 町 | pid | lqr |
|---|---|---|---|
| 3514 | Town13 | 3.1 / 1.9（時間切れ） | 3.1 / 1.2（停止したまま） |
| 3255 | Town13 | 100 / 50.0 | 100 / 18.0 |
| 26405 | Town15 | 100 / 16.4 | 98.5 / 7.3（ルート逸脱） |
| 25381 | Town05 | 100 / 60.0 | 53.2 / 3.2（ルート逸脱） |
| 25378 | Town03 | 100 / 70.0 | 100 / 70.0 |
| 25424 | Town11 | 39.7 / 39.7（時間切れ） | 47.3 / 17.3（時間切れ） |
| 2091 | Town12 | 100 / 80.0 | 31.6 / 12.9（時間切れ） |
| 27494 | Town04 | 18.1 / 18.1（時間切れ） | 18.1 / 7.4（時間切れ） |
| 17569 | Town12 | 100 / 92.1 | 100 / 96.5 |
| 28198 | Town15 | 100 / 60.0 | 29.1 / 4.8（時間切れ） |

- 読み方:
  - **lqr は pid より明らかに悪い**（DS 24 vs 49、衝突 21 vs 7、構造物への衝突 10 回、ルート逸脱 2 回）。10 本中 6 本で lqr が下、同程度が 3 本（25378、27494 の完走率、17569）、lqr が上は 25424 の完走率だけ。同じプランナ・同じ縦方向制御で、横方向の追従器だけを変えた差。
  - 原因はまだ調べていない。仮説: (1) lqr_tracker のゲインと重みはオフライン（replay・rollout）で決めたもので、20 Hz の閉ループと CARLA の車両モデルに合っていない、(2) TrajectoryTracker は 1 m/s 未満で PID に切り替えるので、低速と通常速度の切り替わりで操舵が跳ぶ、(3) B4 の決定（参照の v[0] を現在速度で上書き、停止中は向きを保つ）が閉ループで効いている。C3（閉ループでの制御器の調整）で切り分ける。
  - SR は両方 0 %（違反なしで完走したルートが無い）。min_speed の違反が多い（pid 145、lqr 107）のは、Bench2Drive の MinSpeedTest が区間ごとに周囲の車の速度と比べて数えるため（表の % は全体の比で、100 % を超えても区間ごとの違反は数えられる）。
  - dev10 は 10 本・1 回ずつなので揺れが大きい（許容範囲は DS ±3 とされているが、それより大きく揺れる可能性がある）。同じ設定での再試行はしていない。
- この結果を出すまでに直したこと（TODO.md の A6 に経緯）:
  1. Vulkan の ICD（libGLX_nvidia → libEGL_nvidia。X の無いコンテナで CARLA が出力なしで exit 1 していた）
  2. install_carla.sh の展開済みの判定（展開途中で落ちると再実行で本体を飛ばしていた）
  3. verify_env.py の Vulkan チェック（失敗しても OK と出していた）
  4. VRAM: `CARLA_QUALITY=Low` は Town03・05・11・12 で CARLA が segfault するので使えない。Epic のまま、PyTorch の `max_split_size_mb:64`、backbone を 2 カメラずつ（出力はビット単位で同じ）、cuSOLVER などのハンドルを setup で作る、の 3 つで 12 GB に収めた
- 前の試行の結果（参考。比較には使わない）: OOM で落ちたもの uniad_tiny_pid_dev10/、_r2/、_epic/、_epic2/。Low で 3 本だけ走ったもの uniad_tiny_pid_dev10_low/。実験 exp_epic_split64/。どれも /mnt/data/b2d_eval/ に残してある（消していない）

## C1 全系統の指標の表 — 2026-12-03
- commit: このあとのコミット（agent/C1-collect-metrics）
- コマンド: `make collect-metrics`（`src/tools_eval/collect_metrics.py docs/metrics_sources.json` → `docs/metrics_table.csv` / `.json`）
- 入力: `docs/metrics_sources.json`。この文書の A2・A3（取り直し）と B4 の元ファイル（`logs/agent/rebase-A2-eval-mini.log`、`logs/agent/rebase-A3-eval-vad.log`、`/mnt/data/cosim/control/*`）。10 項目 → 79 行
- 列: record, track, planner, controller, data, commit, metric, value（1 行 = 1 指標）。指標名と定義は `docs/metrics.md`
- 確認: `tests/test_collect_metrics.py`（21 件）。元ファイルの写し（`tests/fixtures/metrics/`）から、この文書の A2・A3・A5・B4 の表の値（L2、衝突率、solve 率、|a| p95、飽和率、δ の向き、rollout の誤差・失敗率）が同じになることを確かめる
- 決めたこと:
  - UniAD と VAD の L2・衝突率は定義が違うので別の名前にした。UniAD は時刻 t の 1 点（`l2_at_{t}s`）、VAD は 0〜t の平均（`l2_avg_upto_{t}s`）。`runs/README.md` の `l2_1s` などはどちらか分からないので使わない。
  - 割合は 0〜1。Bench2Drive の `success_rate` だけは 0〜100（元の表記のまま）。
  - NAVSIM（PDMS）と閉ループ（DS・SR）は読み方（adapter）だけ用意した。まだ記録が無いので `docs/metrics_sources.json` には入れていない（NAVSIM の fixture は形式確認用の合成データ）。A6 の結果は出たら足す。

## C2 UniAD / VAD の追従後の再採点 — 2026-12-03
- commit: 0ba5a52（agent/C2-score-tracked）。イメージ uniad2:latest b1f780895b7c、vad:latest d9807a233409、acados-mpc:latest
- コマンド:
  1. `make record-planning-uniad` / `record-planning-vad`（GPU。通常の評価と同じ推論を、指標の入力を記録しながら回す。同じ推論の計画 `*_plan_rec.npz` も書く）
  2. `make rollout-rec-{uniad,vad} CTRL={lqr,acados}`（A5 と同じ設定: dt_wp 0.5 s、制御周期 0.1 s、N=20、Tf=2.0、wheelbase 2.9）
  3. `make score-tracked-{uniad,vad} CTRL={identity,lqr,acados}`（CPU。上流の指標コードそのもので、計画と追従後の軌跡を採点）
- 出力: /mnt/data/cosim/plans/{uniad,vad}_planning_inputs.npz、{uniad,vad}_plan_rec.npz、{uniad,vad}_score_tracked_{identity,lqr,acados}.json、/mnt/data/cosim/control/{uniad,vad}_tracked_{lqr,acados}_rec.{npz,csv}。ログ logs/agent/C2-*.log
- データ: v1.0-mini val（81 サンプル。VAD は fut_valid_flag が立つ 69 サンプルで平均）

**UniAD**（UniAD の定義: 時刻 t の値。衝突は 81 サンプル中の割合で、0.0123 = 1 サンプル）

| 軌跡 | L2 0.5s | 1.0s | 1.5s | 2.0s | 2.5s | 3.0s | col_box 1.5s | col_box 2.5s |
|---|---|---|---|---|---|---|---|---|
| 計画（= identity） | 0.3794 | 0.8996 | 1.3969 | 1.5338 | 1.8942 | 2.3108 | 0.0123 | 0.0247 |
| LQR で追従 | 0.3779 | 0.8465 | 1.3439 | 1.8046 | 2.3007 | 2.7746 | 0.0123 | 0.0123 |
| acados で追従 | 0.4183 | 0.8107 | 1.1647 | 1.4540 | 1.8248 | 2.2948 | 0 | 0.0123 |

**VAD**（VAD / ST-P3 の定義: 0〜t の平均）

| 軌跡 | L2 1s | 2s | 3s | col_box 2s | col_box 3s |
|---|---|---|---|---|---|
| 計画（= identity） | 0.7746 | 1.3310 | 2.0046 | 0.0036 | 0.0145 |
| LQR で追従 | 0.7781 | 1.3354 | 2.0080 | 0.0036 | 0.0145 |
| acados で追従 | 0.7789 | 1.3326 | 2.0046 | 0.0036 | 0.0145 |

（obj_col はすべて 0。表は collect_metrics の `open_loop_tracked`。`docs/metrics_table.csv` の record=C2）

- 確認:
  - **恒等写像（CTRL=identity）で元の開ループ指標と一致**: UniAD は同じ推論の評価の表（`--eval bbox` で出したもの、logs/agent/C2-record-uniad.log）と全桁一致し、差は 0.0。VAD は A3 の表と表示の桁で一致（plan.npz と記録した予測の差は最大 9.5e-7 m。VAD の plan.npz は float32 の cumsum を経由するため）。テストは tests/test_score_tracked.py（numpy だけで、変換が extract_plan の逆であること、identity で差が厳密に 0 であること、順番違い・別の推論・座標の取り違えを弾くこと）。
  - 計画と記録の対応は毎回確かめる（plan.npz と rollout の poses_plan を指標の座標に戻して、記録した予測と比べる）。UniAD は差 0、VAD は 9.5e-7 m。
  - rollout の誤差は B4 と同じ（UniAD lqr 1.154 / 6.085 m、acados 0.514 / 2.709 m、VAD lqr 0.014 / 0.043 m・失敗 0.37 %、acados 0.039 / 0.082 m）。VAD は B4 と同じ計画、UniAD は新しい推論の計画だが誤差は表示の桁で同じ。
- 分かったこと:
  - **UniAD の推論は回すたびに少し変わる**: 同じイメージ・同じ重みで、L2@1.5s が 1.3972（A2 の取り直し）、1.3974（C2 の 1 回目の記録）、1.3969（2 回目）。最大で約 1.3e-3 m。許容範囲 ±0.02 m の中。VAD は 3 回とも全桁同じ。
  - **UniAD の結果 pkl の planning_traj は x の符号が反転している**: 上流の `PlanningMetric.update` が `trajs[..., 0] = -trajs[..., 0]` をその場で行い、そのテンソルが test.py で pkl に入るため。plan.npz（extract_plan.py）はこの反転後の値から作られている。A4 で「UniAD も VAD も左寄りで符号がそろう」と確かめたのはこの値なので、追従の入力としての扱いは変わらない。score_tracked.py は指標が受け取った反転前の座標に戻して採点する。
- 読み方:
  - VAD は計画を数 cm で追従できるので、追従しても指標はほとんど変わらない（L2 +0.003〜0.004 m、衝突は同じ）。
  - UniAD は追従器で大きく変わる。**acados で追従した軌跡のほうが、計画より正解に近い**（L2@1.5s 1.397 → 1.165、@3.0s 2.311 → 2.295、衝突 2 → 1 サンプル）。UniAD の計画は運動学的に走れない形（最初の区間の向きのずれなど、A4 の注意）を含み、追従器はそれを走れる軌跡に直すので、結果として正解に寄る場面がある。LQR は前半は少し良くなるが、後半（2 s 以降）は計画から離れて悪くなる（L2@3.0s 2.311 → 2.775）。
  - 衝突の変化は 1 サンプル単位（mini は 81 サンプル）で、統計的な差とは言えない。
  - **開ループの限界**: 追従後の軌跡も、記録された正解の未来と比べているだけで、追従誤差が次の観測に戻らない。「追従器を入れると計画の指標がどれだけ変わるか」は分かるが、閉ループでの良し悪しは分からない（閉ループは A6・C3）。

## C3 閉ループでの acados（uniad_tiny、dev10、pid / lqr / acados）— 2026-12-03
- commit: f08dc7c（agent/C3-acados-closedloop）+ run_closedloop.sh の修正（下）。イメージ b2dzoo-acados:latest 6a3aec1cbc2b（b2dzoo:latest 2cc1429aabee + acados v0.4.0 + t_renderer 0.0.34。`make b2d-build-acados`）
- コマンド: `B2D_IMAGE=b2dzoo-acados:latest make b2d-eval ALGO=uniad_tiny ROUTES=dev10 CONTROLLER={acados,lqr} TAG=uniad_tiny_{acados,lqr}_dev10_c3` → `make b2d-compare`。pid は A6 の結果（pid の経路は変えていない。解く処理が無いので solve 時間も無い）
- 設定は A6 と同じ（Epic、`max_split_size_mb:64`、`B2D_BACKBONE_CHUNK=2`、縦方向 PID、1 m/s 未満と短い計画は PID）。acados: N=20、dt 0.1 s、SQP_RTI、HPIPM。solve 失敗時は同じ参照を LQR で解く
- 結果: /mnt/data/b2d_eval/uniad_tiny_{acados,lqr}_dev10_c3/summary.json（`tracker` に集計）、各ルートの save/*/tracker_stats.json、比較表 /mnt/data/b2d_eval/compare.md。ログ logs/agent/C3-eval-{acados,lqr}.log

| 制御器 | run | DS | SR | 完走 | 衝突 | 車線外 | solve p50 / p99 / 最大 [ms] | fallback | 低速で PID |
|---|---|---|---|---|---|---|---|---|---|
| pid | A6（epic3） | **48.82** | 0 % | 7 / 10 | 7 | 2 | —（解く処理なし） | — | — |
| lqr | A6（epic3） | 23.86 | 0 % | 3 / 10 | 21 | 7 | （未計測） | — | — |
| lqr | C3（取り直し） | **20.47** | 0 % | 2 / 10 | 13 | 5 | 1.03 / 1.39 / 8.38 | 0 % | 85.5 % |
| acados | C3 | **17.32** | 0 % | 3 / 10 | 24 | 6 | 0.60 / 0.83 / 1.26 | 0 % | 74.7 % |

- 完了条件: **acados の p99 0.83 ms、lqr の p99 1.39 ms で、20 Hz（50 ms）の制御周期に十分収まる**（最大でも 8.4 ms）。**fallback は 0 回**（acados 6465 ティック、lqr 3901 ティックで解けなかったことがない）ので、acados の結果は acados で走った結果。
- GPU 使用量の最大: 11855 MiB（acados と lqr を通した値。logs/agent/C3-vram.txt）

ルートごと（完走率 % / ルートのスコア）:

| ルート | pid（A6） | lqr（A6） | lqr（C3） | acados（C3） |
|---|---|---|---|---|
| 3514 | 3.1 / 1.9 | 3.1 / 1.2 | 4.6 / 2.8 | 3.1 / 1.1 |
| 3255 | 100 / 50.0 | 100 / 18.0 | 87.2 / 17.0（停止） | 18.0 / 11.7（停止） |
| 26405 | 100 / 16.4 | 98.5 / 7.3 | 46.9 / 17.1（停止） | 100 / 58.2 |
| 25381 | 100 / 60.0 | 53.2 / 3.2 | 100 / 25.4 | 100 / 5.1 |
| 25378 | 100 / 70.0 | 100 / 70.0 | 100 / 44.9 | 95.8 / 2.6（停止） |
| 25424 | 39.7 / 39.7 | 47.3 / 17.3 | 44.4 / 25.5 | 49.1 / 15.0 |
| 2091 | 100 / 80.0 | 31.6 / 12.9 | 19.8 / 19.8 | 22.4 / 13.7 |
| 27494 | 18.1 / 18.1 | 18.1 / 7.4 | 15.9 / 15.9 | 15.9 / 15.9 |
| 17569 | 100 / 92.1 | 100 / 96.5 | 53.1 / 34.0 | 100 / 33.8 |
| 28198 | 100 / 60.0 | 29.1 / 4.8 | 71.5 / 2.5（停止） | 62.0 / 16.2 |

- 読み方:
  - **追従器を替えると悪くなる。pid（DS 49）> lqr（20〜24）≈ acados（17）**。acados も lqr も、解く時間・解けなさの問題ではない（どちらも 1 ms 前後で、失敗 0）。
  - **同じ設定の取り直しでの揺れ**: lqr の DS は 23.86 → 20.47（差 3.4。許容範囲 ±3 を少し超える）。ルート単位では大きく揺れる（25381 は 53 % → 100 %、17569 は 100 % → 53 %）。dev10・1 回ずつでは、lqr と acados の差（DS 3〜6）は揺れと区別できない。pid との差（DS 25〜30）は揺れより十分大きい。
  - **追従器が実際に操舵していたのはティックの 15〜25 % だけ**（残りは 1 m/s 未満か計画が短くて PID）。追従器の区間の操舵と、PID との切り替えで、衝突・停止が増えていると考えられる。B4 で決めた参照の作り方（v[0] を現在速度で上書き）や、低速しきい値の前後での切り替えが候補。どちらが効いているかは、低速しきい値や切り替え方を変えた run で切り分ける必要がある（C3 の範囲外。新しい項目にするかは人間が決める）。
  - SR はどれも 0 %（違反なしで完走したルートが無い）。
- 途中で起きたこと:
  - acados の run の 7 本目（2091、16.9 s）で評価器の python が segfault（カーネルログ `segfault at 0 ip 0`。null 関数ポインタの呼び出し）。同じルートの再試行では落ちなかった（再現しない）。A6 の pid / lqr 20 本では一度も起きていないので acados（C）が第一の容疑だが、未確認。C3 の 20 本では 1 回。
  - そのとき run_closedloop.sh が止まったまま再起動しなかった（約 1 時間）。評価器が起動した CARLA が `| tee` のパイプを受け継ぐので、評価器が死んでも tee が終わらない。プロセス置換（`> >(tee ...)`）に変え、評価器の終了コードを出して CARLA を止めるようにした（同じ形の小さなスクリプトで、旧は止まり新は即座に戻ることを確認）。

## C4 停止線の制約（オフライン、nuScenes mini、VAD の計画）— 2026-12-08
- 決定: 正にするのは CARLA の地図 API（人間の判断。docs/c4_traffic_rules.md）。オフラインは nuScenes の地図の `stop_line`。地図からの取り出しは provider に分け、制約の計算は `src/adenv/traffic/`（numpy だけ）
- 制約のかけ方: 計画の経路はそのまま、経路に沿った時間だけを付け直す（`v_cap(s) = min(v_max, sqrt(2·a_brake·(s_stop − s)))`、s_stop は停止領域の手前 margin）。付け直した計画は同じ形（M+1 点、dt）なので、PID・LQR・acados のどれにもそのまま渡せる
- commit: このあとのコミット（agent/C4-traffic-constraints）
- コマンド（このときは worktree のコードをコンテナに docker cp して実行。マージ後は make で）:
  1. `make traffic-areas`: `nusc_stop_areas.py`（uniad2）。81 フレームの半径 50 m の停止線 832 本（横断歩道 246、停止標識 182、信号 72、右左折 332）→ /mnt/data/cosim/plans/stop_areas.npz
  2. `make traffic-rollout CTRL={lqr,acados}`: `traffic_rollout.py`（acados）。停止標識と信号（nuScenes に色が無いので全部赤とみなす）の領域に計画が入るフレームを、制約なし・ありで追従（A5 と同じ rollout: 制御 0.1 s、N=20、Tf=2.0、wheelbase 2.9、margin 1.0 m、a_brake 3.0 m/s²）→ /mnt/data/cosim/plans/vad_traffic_{lqr,acados}.json
- 座標の確認: VAD の計画は「原点 = 自車の中心、軸 = LIDAR_TOP」。nuScenes の自車位置から作った正解の未来位置を、VAD が記録した正解軌跡（C2 の記録）と比べて、69 フレームで中央値 4.9 cm（LiDAR の取り付け位置ぶん平行移動すると一律 0.9 m ずれる → 平行移動しないのが正しい）。順番も UniAD のトークンの順と一致。ただし 24 フレームでは 0.2〜0.87 m ずれる（自車の yaw だけで回しても同じなので、VAD の正解軌跡の作り方の違い。時刻のずれとみられる）

| 制御器 | 停止の場面 | 止まれる場面* | 違反（全部） | 違反（止まれる場面） | 停止位置の誤差（止まれる場面、平均 / 最大） |
|---|---|---|---|---|---|
| LQR・制約なし | 5（すべて信号） | 3 | 5 | 3 | 10.49 / 13.08 m（線を越えて走る） |
| LQR・制約あり | 5 | 3 | 2 | **0** | **0.34 / 0.42 m** |
| acados・制約なし | 5 | 3 | 5 | 3 | 10.49 / 13.08 m |
| acados・制約あり | 5 | 3 | 2 | **0** | **0.23 / 0.64 m** |

\* 現在速度から追従器の最大減速 4 m/s² で s_stop までに止まれる（v0²/(2·4) ≤ s_stop）。止まれない 2 場面は停止点まで 6.8 m（8.4 m/s）と 2.7 m（8.5 m/s）で、どの制御でも止まれない（実際の運転なら黄信号で通過する判断。その判断はここではしていない）

- 読み方: 止まれる場面では、制約ありで違反 0、停止位置の誤差は 0.2〜0.6 m（acados のほうが平均で近い）。制約なしは全部の場面で停止線を越える（記録された運転は青で通過しているので当然。オフラインは「赤だったら」の幾何の確認）。
- 限界: mini は信号の場面が 5 つだけで、停止標識の場面は無かった。信号の色と速度制限は nuScenes に無いので、信号の判断と速度制限は閉ループ（CARLA）で確かめる。

## C4 Lanelet2 の地図とルート一覧（オフライン、CARLA の OpenDRIVE、Bench2Drive-220）— 2026-12-08
- Lanelet2: タグ 1.2.3、コミット ae39c8d673264afac2339c4f0252df53a7ba82dd、wheel `lanelet2-1.2.3-cp38-cp38-manylinux_2_27_x86_64.whl`（sha256 96e1cbfb7877a418c784e345ff15d75e5218759f5eb54296fcad68dc6566a21a）。`external/lock.json`
- 地図（`make lanelet2-maps`、b2dzoo イメージ、全 12 町 約 40 秒）: lanelet / 信号 / 停止標識 = Town01 124/72/0、Town03 411/112/18、Town04 463/121/9、Town05 482/200/34、Town07 276/42/42、Town10HD 168/58/7、Town11 2,355/1,373/0、Town12 7,810/3,109/1,723、Town13 9,275/3,036/3,461、Town15 890/72/14。車線キーの重複は各町 0〜1
- ルート（`make lanelet2-routes`）: 220 ルートで lanelet の切れ目 0・引けない点 0。信号を越える 58、停止標識を越える 30。選んだ 10 本は `closedloop/routes/stopline10.txt`
- テスト: `make lanelet2-test` 66 件通過（地図・ルート・実行時・Town01 の実地図での provider・追従器）
- 閉ループの比較は次の節
- 詳細: docs/c4_traffic_rules.md の「閉ループは Lanelet2 で」。commit: 1a29620（agent/C4-traffic-constraints）

## C4 閉ループの比較（uniad_tiny、stopline10、pid / lqr / acados × TRAFFIC off / lanelet2 / lanelet2+START_IGNORE）— 2026-12-11
- commit: off・lanelet2 は 16ef312、lanelet2+START_IGNORE は d6fb806 のコード（agent/C4-traffic-constraints → agent/C4-start-ignore）。B2D_IMAGE=b2dzoo-acados:latest、CARLA Epic、TRAFFIC_GEOM=actor
- コマンド: `make b2d-eval ALGO=uniad_tiny CONTROLLER=<c> ROUTES=stopline10 TRAFFIC=<off|lanelet2> TAG=…` → `make b2d-compare`（logs/agent/c4_stopline10.sh、c4_pid_l2s.sh、c4_l2s_r2.sh）。worktree から動かすので `COMPOSE_PROJECT_NAME=adenv`
- 結果: /mnt/data/b2d_eval/uniad_tiny_<c>_stopline10_<off|l2|l2s>_c4*/、比較 /mnt/data/b2d_eval/compare.md。9 run とも 10/10 ルート、Agent crashed 0
- 回し直し: acados × lanelet2 は 1 回目（`…_l2_c4`）が CARLA の segfault → CUDA OOM で 8/10 crashed → `…_l2_c4r2`。lqr × START_IGNORE は 1 回目が Town13 のルート 3876 でホストが固まり（21:30、21:48 に再起動）、再開時に CUDA OOM（CARLA 9.4 GB + デスクトップ 1.35 GB）→ デスクトップのアプリを閉じて（GPU 555 MiB）`…_l2s_c4r2` で最初から。このときの最大 GPU 使用は 11.8 GB / 12.3 GB

| 制御 | TRAFFIC | DS | RC | 停止標識違反 | 赤信号違反 | 動けず打ち切り | 衝突（車・構造物・歩行者） |
|---|---|---|---|---|---|---|---|
| pid | off | 33.1 | 61.6 | 4 | 1 | 5 | 10 |
| pid | lanelet2 | 11.3 | 42.2 | 1 | 2 | 8 | 13 |
| pid | lanelet2 + START_IGNORE | **48.9** | **79.9** | 4 | 2 | **3** | **8** |
| lqr | off | 4.7 | 28.1 | 1 | 0 | 10 | 22 |
| lqr | lanelet2 | 6.9 | 17.5 | 1 | 0 | 7 | 9 |
| lqr | lanelet2 + START_IGNORE | 3.9 | 14.5 | 3 | 0 | 7 | 19 |
| acados | off | 4.8 | 22.1 | 4 | 0 | 7 | 13 |
| acados | lanelet2 | 1.7 | 14.0 | 1 | 1 | 8 | 22 |
| acados | lanelet2 + START_IGNORE | 6.1 | 18.9 | 4 | 0 | 9 | 20 |

- 読み方（pid）: START_IGNORE なしの lanelet2 は、出発地点の停止線で止めたあと uniad_tiny の計画が止まったままになり（2416・25968・25975 で RC 0）、DS 33.1 → 11.3 と悪化。出発時に 10 m 以内の線を無視すると DS 48.9・RC 79.9 で制約なしも上回る（2416・25975 が完走、3189・3905 も DS 80）
- 読み方（lqr・acados）: どの TRAFFIC でも DS 2〜7・RC 14〜28 で、ほぼ全ルートで構造物・車との衝突や打ち切り。制約の効果より追従器そのものの問題が大きい（C3a の acker と pid の違いの調査を先にする）
- 停止標識: 出発地点のすぐ前の停止標識（2416・3904・3905）は、制約なしでも Bench2Drive の RunningStopTest で違反になる（標識から 4 m 以内で一度止まる必要がある）。START_IGNORE はこれも無視するので、pid の停止標識違反は 4 件に戻った（制約なしと同じ）。信号（25968・25975）は出発地点で無視しても赤信号違反にならない
- 原因 2（プランナが再発進しない）: 止められている間に uniad_tiny 自身の計画の速度が 2〜3 フレームで 0 になり（25968 で desired_speed 4.3 → 0）、停止の保持が解けても計画が止まったまま。制約なしでも 3144・3876 は出発地点から動かない（同じ癖）
- 地図の線と actor の位置のずれ（`traffic.geom_offsets_m`）: 停止標識 −3.3〜+2.0 m、信号 −3〜−11 m（Town07 が −7〜−11 m）
- 停止位置の誤差は、止まったあとに動けなくなる例と追従器の衝突が多く、意味のある比較にならないので出していない
- 次の候補: START_IGNORE を信号だけにし、出発地点の停止標識は「前に出て標識の 4 m 以内で止まり直す」扱いにする（停止標識違反 3 件ぶん）。lqr・acados は C3a のあとで取り直す

## C3a 追従器の重みと目標点ゲート / C4 出発地点の停止標識（uniad_tiny）— 2026-12-11
- commit: 628de10（agent/C3a-C4-runs = agent/C3a-tracker-gap 5b6a5e7 + agent/C4-start-stopsign fce6490）。B2D_IMAGE=b2dzoo-acados:latest、CARLA Epic
- コマンド: `logs/agent/c3a_runs.sh`（10:10 の電源断のあと `c3a_runs_resume.sh` で RESUME）→ `make b2d-compare`
- 原因の分析（GPU なし）: `scripts/c3a_tracker_gap.py`（pid の経路から外れた時刻とその時の操舵）、`scripts/c3a_replay.py`（記録したフレームを追従器に通し直す）、図 `docs/figures/c3a_divergence.png`（`scripts/c3a_plot_divergence.py`）。B2D の PID はルートの目標点のほうが角度が小さいとき目標点に向けて操舵する（use_target_to_aim）。追従器は計画だけを追い、既定の重みでは操舵が pid の 5〜10 倍強い（pid の |steer| 平均 0.06 に対し lqr 0.29、acados 0.61）

| 制御 | 設定 | ルート | DS | RC | 停止標識違反 | 赤信号違反 | 打ち切り | 衝突 |
|---|---|---|---|---|---|---|---|---|
| pid | — | c3a4 | 71.5 | 87.6 | | | | |
| lqr | 既定の重み | c3a4 | 4.2 | 23.2 | | | | |
| lqr | Q=1,1,1,1 R=0.1,100 | c3a4 | **41.9** | 50.4 | | | | |
| acados | 既定の重み | c3a4 | 5.2 | 25.0 | | | | |
| acados | W=1,1,0.5,2,0.1,50 | c3a4 | 5.3 | 59.8 | | | | |
| pid | — | stopline10 | 33.1 | 61.6 | 4 | 1 | 5 | 10 |
| lqr | 既定の重み | stopline10 | 4.7 | 28.1 | 1 | 0 | 10 | 22 |
| lqr | 目標点ゲート | stopline10 | 35.0 | 63.9 | 4 | 1 | 5 | 7 |
| acados | 既定の重み | stopline10 | 4.8 | 22.1 | 4 | 0 | 7 | 13 |
| acados | 目標点ゲート | stopline10 | **37.9** | **68.0** | 4 | 1 | 5 | 6 |
| pid | lanelet2 + START_IGNORE（信号・停止標識とも無視） | stopline10 | **48.9** | **79.9** | 4 | 2 | 3 | 8 |
| pid | lanelet2 + 信号は無視・停止標識は 2 m 保留、停止の判定 3.5 m | stopline10 | 38.6 | 62.5 | **1** | 2 | 5 | 9 |

- c3a4 は 2416・3904・25975・3905（`closedloop/routes/c3a4.txt`）。c3a4 の pid・既定の重みの値は C4 の stopline10 の run の同じ 4 ルートの平均
- 読み方: 目標点ゲートを入れると lqr・acados とも pid 並み以上（ゲートが効いたのは追従したティックの 33〜34 %）。重みの調整は lqr には効く（4.2 → 41.9）が acados は DS が上がらない（完走率だけ上がる。C9）。停止標識を保留にすると 3904・3905 は違反なしで DS 100 になったが、2416・3189・27529 では止まったあと uniad_tiny が再発進せず DS が下がった

## C4 停止標識のあとの再発進（uniad_tiny、pid × lanelet2、stopline10）— 2026-12-15
- commit: 047d2f8（agent/C4-restart）。B2D_IMAGE=b2dzoo-acados:latest、CARLA Epic、TAG=uniad_tiny_pid_stopline10_l2r_c4
- コマンド: `logs/agent/c4_restart.sh`（`make b2d-eval ALGO=uniad_tiny CONTROLLER=pid ROUTES=stopline10 TRAFFIC=lanelet2 TRAFFIC_RESTART=1`）、12-15 20:31〜22:56
- 変更: 停止標識の「止まった」とみなす範囲の既定を actor 幾何で 3.5 → 3.9 m（B2D の PID は計画の速度 < 0.4 m/s でブレーキするので停止点の約 1.6 m 手前＝線から約 3.6 m で止まる。27529 は 3.5 m に入らず制約が解けなかった）。`TRAFFIC_RESTART=1`: 停止標識が解けたあと uniad_tiny の計画が 1 m 未満なら、Lanelet2 の中心線（分岐はルートの目標点に近いほう）を 2 m/s で進む計画に差し替える（解けた地点から 10 m・20 s まで。信号などの制約はそのまま。他の車・歩行者は見ない）

| 設定 | DS | RC | 停止標識違反 | 赤信号違反 | 打ち切り | 衝突 |
|---|---|---|---|---|---|---|
| 制約なし（C4） | 33.1 | 61.6 | 4 | 1 | 5 | 10 |
| lanelet2 + START_IGNORE（信号・停止標識とも無視、C4） | 48.9 | 79.9 | 4 | 2 | 3 | 8 |
| lanelet2 + 停止標識は 2 m 保留、判定 3.5 m（C3a 節） | 38.6 | 62.5 | 1 | 2 | 5 | 9 |
| lanelet2 + 停止標識は 2 m 保留、判定 3.9 m だけ（切り分け） | 40.1 | 66.8 | 1 | 2 | 4 | 10 |
| lanelet2 + 停止標識は 2 m 保留、判定 3.9 m + 再発進 | **55.3** | **81.5** | **0** | 2 | 3 | 9 |

- ルート別（前の行 → この行）: 2416 5.4 → **100**（解けたあと 7 ティックだけ差し替え、そのあとは uniad_tiny が自分で走った）、27529 28.7 → 20.6（制約が解けて RC 28.7 → 64.3 まで進んだが、その先で構造物・車と衝突して打ち切り）、3189 12.9 → 100（停止標識の制約も差し替えも一度も効いていない。run ごとのばらつき）、3904・3905・25975 は 100 のまま、3144 は 0 のまま（出発地点から動かない、制約なしでも同じ）
- 差し替えが動いたのは 2416（7 ティック）と 3904（1 ティック）だけ。停止標識が解けたのは 2416・27529・3904・3905 の 4 ルート
- 切り分けの run（3.9 m だけ、`TRAFFIC_RESTART=0`、TAG=uniad_tiny_pid_stopline10_l2n39_c4、commit 3a6cff9、`logs/agent/c4_near39.sh`、12-15 23:28〜12-16 02:17、10/10）。各設定 1 本ずつ。ルート別の DS（3.5 m → 3.9 m → 3.9 m + 再発進）:
  - 再発進の差し替え: 2416 が 5.4 → 5.4 → 100。差し替えなしの 2 本はどちらも停止標識が解けたあと計画が 0 のままで、差し替えた run だけ走り出した。効果が記録で裏付けられるのはこれだけ（全体の DS で約 +9.5）
  - 判定 3.9 m: **効果は確認できない**（全体の 38.6 → 40.1 は別ルートの差）。27529 は 28.7 → 23.0 → 20.6（RC 28.7 → 23.0 → 64.3）。3.9 m だけの run では線の約 7.4 m 手前で計画がほぼ 0 になって止まり、制約は解けていない。RC 64.3 の run で止まったのは線から約 3.46 m で、3.5 m でも解けた可能性がある。当初「27529 の RC の伸びは 3.9 m の効果」と書いたのは誤り
  - ばらつき: 3189 は 12.9 → 28.8 → 100（停止標識違反 1 → 1 → 0）だが、3 本とも停止標識の制約・差し替えは 0 ティック。再発進ありとなしの差 15.2 のうち約 7.1 はこのルート
- 残った問題: 停止標識の手前（3.9 m より遠く）で計画が 0 になると、制約が解けないので差し替えも始まらない（27529）
- 設定の記録: 各ルートの `tracker_stats.json` の `traffic`（geom、margins、start_ignore、stop_near=3.9、restart=true、lanelet2_commit）。restart_v・restart_dist・restart_s・start_defer はこの run では既定値（2 m/s・10 m・20 s・2 m）で、stats に入れたのはこの run のあと（次の run から記録）。`run_info.txt` には TRAFFIC 系の設定が入っていない

### 確認の run: 再発進だけ（r）と再発進 + 接近（ra）、2416・27529 を 3 回ずつ — 2026-12-16
- commit: e5b1fca（agent/C4-restart）。pid × lanelet2、ROUTES=c4stop2、CARLA Epic、TAG=uniad_tiny_pid_c4stop2b_{r_1,r_2,r_3,ra_1,ra_2,ra_3b}
- コマンド: `logs/agent/c4_approach2.sh`（12-16 09:17〜12:27、交互に実行）、`logs/agent/c4_approach3.sh`（ra_3b、12:28〜12:58）
- ra_3 は無効: 最初の推論で `CUDA error: out of memory`（2 ルートとも 0 ティック、DS 0）。原因は未特定。直後に同じ設定で回した ra_3b は正常。集計には ra_3b を使う

| run | 2416 DS | 27529 DS | 27529 RC | 27529 の結果 | 接近 / 再発進のティック（27529） |
|---|---|---|---|---|---|
| r_1 | 100 | 5.6 | 100 | 完走、車と衝突 5 | – / 0 |
| r_2 | 100 | 36.0 | 100 | 完走、車と衝突 2 | – / 0 |
| r_3 | 100 | 6.8 | 77.1 | 時間切れ（TickRuntime）、車と衝突 4 | – / 0 |
| ra_1 | 100 | 12.0 | 74.3 | 打ち切り、車と衝突 3 | 128 / 7 |
| ra_2 | 100 | 33.3 | 61.4 | 打ち切り、柵と衝突 1 | 126 / 5 |
| ra_3b | 100 | 21.7 | 67.1 | 打ち切り、車・静止物と衝突 各 1 | 0 / 0 |
| 平均 r / ra | 100 / 100 | 16.1 / 22.3 | 92.4 / 67.6 | | |

- 再発進: 2416 は 6/6 本で違反なしの完走（毎回 6〜7 ティック差し替え）。効果は再現する
- 接近: 動作を CARLA で確認。ra_1・ra_2 は線の約 20 m 手前で計画がほぼ 0 になって止まり、補助で進んで停止点の約 1.5 m 手前で止まり、制約が解けて線を越えた。停止標識違反は 6 本とも 0
- 接近の補助で点数が良くなったとは言えない: 27529 の DS の差（+6.2）は run ごとのばらつき（5.6〜36.0）より小さく、RC は ra のほうが低い（92.4 → 67.6）。ra_3b は補助が一度も働いていないので、RC の差のすべてが補助によるものではない。補助が働いた 2 本で、補助なしなら止まったままだったかは対照がなく分からない
- 27529 の DS を下げているのは標識のあとの衝突（補助のない run でも起きる）。ra の 3 本と r_1・r_3 はルートの車線も外れた。補助が終わったあとの曲がり方に影響したかは、この本数では分からない
- 既定値は TRAFFIC_RESTART・TRAFFIC_APPROACH とも 0 のまま

### lqr・acados に lanelet2 + 再発進（stopline10、目標点ゲートあり）— 2026-12-16
- commit: 9b72b6e のコード（agent/C4-restart）。TARGET_GATE=1・TRAFFIC=lanelet2・TRAFFIC_RESTART=1・TRAFFIC_APPROACH=0、重みは既定、CARLA Epic、TAG=uniad_tiny_{lqr,acados}_stopline10_l2r_gate_c4
- コマンド: `logs/agent/c4_restart_lqr_acados.sh`（lqr 13:34〜15:31、acados 15:31〜18:14）。各 10/10、追従器・交通規則のエラー 0、acados の fallback 0。各設定 1 本ずつ

| 制御器 | 設定 | DS | RC | 完走 | 停止標識違反 | 赤信号違反 | 打ち切り | 衝突 |
|---|---|---|---|---|---|---|---|---|
| lqr | ゲートだけ（C3a） | 35.0 | 63.9 | 5 | 4 | 1 | 5 | 7 |
| lqr | ゲート + lanelet2 + 再発進 | **50.8** | **81.8** | 7 | **0** | 3 | 3 | 8 |
| acados | ゲートだけ（C3a） | 37.9 | 68.0 | 5 | 4 | 1 | 5 | 6 |
| acados | ゲート + lanelet2 + 再発進 | 39.0 | 64.4 | 3 | **0** | 2 | 7 | 10 |
| pid（参考） | lanelet2 + 再発進 | 55.3 | 81.5 | 7 | 0 | 2 | 3 | 9 |

ルート別の DS（ゲートだけ → 今回）:

| ルート | lqr | acados | 今回、停止の制約か再発進が働いたか |
|---|---|---|---|
| 2416 | 65.2 → 100 | 32.4 → 40.1 | 両方（再発進 7 / 8 ティック） |
| 3904 | 80.0 → 6.1 | 48.0 → 100 | 両方（停止標識） |
| 3905 | 14.1 → 100 | 26.2 → 41.3 | 両方（停止標識）。acados は下の不具合で打ち切り |
| 25968 | 88.7 → 73.3 | 88.7 → 10.2 | 両方（信号） |
| 27529 | 7.5 → 30.8 | 33.1 → 16.2 | 両方（停止標識。再発進は acados の 4 ティックだけ） |
| 25975 | 54.9 → 87.6 | 90.9 → 100 | なし |
| 3144 | 0 → 64.8 | 0 → 4.8 | なし |
| 3189 | 24.6 → 0 | 8.6 → 3.4 | なし |
| 3876 | 0 → 17.5 | 22.4 → 23.9 | なし |
| 27582 | 15.5 → 27.3 | 28.9 → 50.0 | なし |

- 停止標識違反は lqr・acados とも 4 → 0
- 再発進は 2416 で lqr・acados とも働いて走り出した。lqr は完走（100）、acados はそのあと車と衝突して打ち切り
- lqr の +15.8 のうち約 10.2 は、停止の制約も再発進も働いていないルートの差（速度上限の影響と run ごとのばらつきは分けられない）。制約が働いた 5 ルートの寄与は約 +5.5。全部を lanelet2 + 再発進の効果とは言えない
- acados は良くなっていない（+1.1）。3905 を除いた 9 ルートでも 39.2 → 38.7。打ち切りの多くは衝突のあと
- **見つかった不具合**: acados の 3905 は左折で大きく内側に入り、対向車線に乗った（自車の向きと車線の向きの内積 -1.00〜-0.90）。その車線の、対向車向けの停止標識（STOP_SIGN:20367）の制約がかかり、止まったまま解けず RC 41 で打ち切り。解けなかったのは、判定に使う線の中点の前方距離が 4.44 m > 3.9 m だったため（制約は線の裏側から 2 m 幅の帯に入る所で効き、経路に沿って 3.24 m）。Town13 の地図と記録した姿勢・計画から再現し、停止点までの距離は記録と一致（1.238 と 1.24 m）
- 直し方: 自車の向きと車線の向きの内積が -0.17 未満なら停止標識を対象外にする（採点側の `RunningStopTest` と同じ条件）。当初の案「中点と経路の距離の小さいほうで判定する」は採らない。原因は標識の向きで、採点側の 4 m の判定より先に制約を解くと違反になり得る

### 対向車線の停止標識を除く修正の確認（acados、4 ルート）— 2026-12-16
- commit: 7bdd576。`logs/agent/c4_oncoming.sh`（19:30〜20:15）、ROUTES=c4stop4、TARGET_GATE=1・TRAFFIC=lanelet2・TRAFFIC_RESTART=1、TAG=uniad_tiny_acados_c4stop4_l2r_gate。4/4、エラー 0、fallback 0。1 本だけ

| ルート | ゲートだけ DS / RC | 修正前 DS / RC | 修正後 DS / RC | 修正後の結果 | 対向の標識を除いたティック |
|---|---|---|---|---|---|
| 2416 | 32.4 / 100 | 40.1 / 72.1 | 47.4 / 100 | 完走、車と衝突 1 | 23 |
| 3904 | 48.0 / 100 | 100 / 100 | 35.4 / 100 | 完走、車と衝突 2 | 34 |
| 3905 | 26.2 / 50.4 | 41.3 / 41.3 | 18.1 / 59.6 | 打ち切り、車と衝突 2 | 55 |
| 27529 | 33.1 / 94.3 | 16.2 / 62.8 | 0 / 0 | 打ち切り（出発直後に停止） | 0 |
| 平均 | 34.9 / 86.2 | 49.4 / 69.0 | 25.2 / 64.9 | | |

- 修正は働いた: 3905 でまた対向車線に入ったが、その標識では止まらず先へ進んだ（RC 41.3 → 59.6）。停止標識違反は 4 ルートとも 0
- 点数は上がっていない。3905 は対向車線側を走ったまま車 2 台と衝突して打ち切り（DS 41.3 → 18.1）。標識で止まり続けることが衝突を隠していた形で、残る原因は左折で内側に入ること（C9）
- 27529 は線の約 20 m 手前で uniad_tiny の計画がほぼ 0 になり止まったまま。接近の補助（この run では無効）が対象にしている状況で、修正とは無関係
- 1 本ずつでばらつきが大きい（3904 は 100 → 35.4）。平均の差を修正の効果・悪化とは読めない
