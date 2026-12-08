# 指標の定義（全系統の表）

`src/tools_eval/collect_metrics.py` が出す表（`docs/metrics_table.csv` / `.json`）の指標名と定義。
**定義が違う値には違う名前を付ける**（例: UniAD と VAD の L2 は別の名前）。ここに無い名前を collector が出すと
`ValueError` で止まる（`METRIC_PATTERNS`）。新しい指標を足すときは、この文書と `METRIC_PATTERNS` を同時に直す。

## 表の形

1 行 = 1 指標の縦長の表。

| 列 | 意味 |
|---|---|
| `record` | 元になった `docs/baseline.md` の記録（A2-rebase、B4 など） |
| `track` | 系統: `open_loop` / `open_loop_tracked`（C2: 追従後の軌跡で開ループ指標を採点し直したもの）/ `tracking_replay` / `tracking_rollout` / `navsim` / `closed_loop` / `stop_offline_raw`・`stop_offline_constrained`（C4: 停止線の制約なし・あり）|
| `planner` | プランナ（uniad、vad、uniad_tiny、sparsedrivev2 など） |
| `controller` | 制御器（lqr、acados、pid。開ループは `none`） |
| `data` | データ（nuscenes-mini-val、bench2drive-dev10 など。CARLA の画質を変えたときは名前に入れる） |
| `commit` | その記録を取ったときのコミット |
| `metric` | 指標名（下の表） |
| `value` | 値。件数は整数、割合は 0〜1（% ではない） |

入力は `docs/metrics_sources.json`（どのファイルを、どの読み方で、どの記録として読むか）。
ファイルに無い値（評価中に測った `vram_peak_mib` など）は、その項目の `values` に直接書く（名前の検査は同じ）。
`make collect-metrics` で表を作り直す。元のファイルは `logs/agent/` と `/mnt/data` にあり git 管理外なので、
作り直せるのは記録を取ったマシンだけ。テストは `tests/fixtures/metrics/` の写しで同じ値になることを確かめる。

## 開ループ（nuScenes）

UniAD と VAD は同じ「L2」「衝突率」という言葉で、別の量を出している。

| 指標 | 定義 | 出す元 |
|---|---|---|
| `l2_at_{t}s`（t = 0.5〜3.0） | 時刻 t の 1 点での計画と正解の距離 [m] の、サンプル平均 | UniAD（`planning_evaluation_strategy="uniad"`。`PlanningMetric.compute_L2` を時刻ごとに平均） |
| `col_obj_at_{t}s` | 時刻 t に、計画点が物体の占有グリッドと重なったサンプルの割合 | UniAD |
| `col_box_at_{t}s` | 時刻 t に、自車の箱が物体と重なったサンプルの割合 | UniAD |
| `l2_avg_upto_{t}s`（t = 1, 2, 3） | 0〜t 秒の各点の距離の平均（ADE）[m] の、サンプル平均 | VAD（ST-P3 の定義。`VAD.compute_planner_metric_stp3`） |
| `col_obj_avg_upto_{t}s` | 0〜t 秒の各点の衝突（占有グリッド）の有無の平均の、サンプル平均 | VAD |
| `col_box_avg_upto_{t}s` | 0〜t 秒の各点の衝突（自車の箱）の有無の平均の、サンプル平均 | VAD |

- UniAD の表を `planning_evaluation_strategy="stp3"` で出した場合は 0〜t の平均になる。collector はその表を読まずに止まる（名前が `l2_at_` のまま混ざらないように）。
- `runs/README.md` の標準名 `l2_1s` などは定義が名前から分からないので、この表では使わない。
- `open_loop_tracked`（C2、`score_tracked.py`）も同じ名前・同じ定義（上流の指標コードそのもの）。違うのは採点する軌跡だけで、
  計画の代わりに追従器（`controller` 列）が走った軌跡を使う。`controller=identity` は計画どおりに走る追従器で、
  `open_loop` と同じ値になる。開ループのままなので、追従誤差は次の観測に戻らない（閉ループの評価ではない）。

## 追従制御（オフライン）

replay と rollout の違いは `docs/baseline.md` の「replay と rollout の説明」を参照。

| 指標 | 定義 |
|---|---|
| `replay_frames` | フレーム数 |
| `replay_solve_rate` | ソルバが成功した（`solver_status == 0`）フレームの割合 |
| `replay_abs_a_p95` | 各フレームの最初の加速度入力の絶対値 [m/s²] の 95 パーセンタイル（最近傍順位） |
| `replay_abs_delta_p95` | 同じく操舵角 [rad] |
| `replay_sat_a_rate` | 加速度が境界 [-4, 2] m/s² から 1e-6 以内のフレームの割合 |
| `replay_sat_delta_rate` | 操舵角が境界 [-0.6, 0.6] rad から 1e-6 以内のフレームの割合 |
| `replay_delta_pos_frames` / `replay_delta_neg_frames` | 操舵角が正（左）/ 負（右）のフレーム数 |
| `rollout_frames` | フレーム数（1 フレーム = その時点の計画を全区間走らせた 1 回） |
| `rollout_err_max_mean` | 各フレームの最大追従誤差 [m] の平均 |
| `rollout_err_max_p95` | 同じく 95 パーセンタイル（最近傍順位） |
| `rollout_fail_rate` | ソルバ失敗のステップの割合の、フレーム平均 |
| `rollout_sat_delta_rate` | 操舵角が飽和したステップの割合の、フレーム平均 |

境界は `src/control/lqr_tracker.py` と `uniad_vad_acados_mpc.py` の値（どちらも同じ）。

## NAVSIM

| 指標 | 定義 |
|---|---|
| `pdms_plan` | 計画そのままの PDM スコアの平均（`navsim_cosim.py score`） |
| `pdms_tracked` | 追従器で走らせた後の軌跡の PDM スコアの平均（同じトークン） |
| `pdms_delta` | `pdms_tracked - pdms_plan` |
| `pdms_tokens` | 両方で有効だったトークン数 |
| `pdms_n_worse` / `pdms_n_better` | 追従後に下がった / 上がったトークン数 |

## 閉ループ（Bench2Drive）

`summarize_closedloop.py` の `summary.json`、または `runs/<id>/metrics.json`（`mode: closed_loop`）から読む。

| 指標 | 定義 |
|---|---|
| `driving_score` | Bench2Drive の DS（ルートごとの完走率 × 違反の係数の平均、0〜100） |
| `success_rate` | 違反なしで完走したルートの割合 [%]（**この指標だけ 0〜100**。Bench2Drive の表記に合わせる） |
| `driving_efficiency` / `driving_smoothness` | Bench2Drive の効率・滑らかさ（220 ルートのときだけ意味がある） |
| `n_routes` / `n_recorded` / `n_completed` | ルート数 / 結果が記録されたルート数 / 完走したルート数 |
| `infr_<種類>` | 違反の件数（`collisions_vehicle`、`red_light`、`outside_route_lanes` など。summary.json の `infractions` のキー） |
| `tracker_solve_ms_p50` / `tracker_solve_ms_p99` / `tracker_solve_ms_max` | 追従器（lqr / acados）の 1 回の解く時間 [ms]（`time.perf_counter` で測った壁時計時間）の、全ルート・全ティックでの 50 / 99 パーセンタイル（線形補間）と最大。低速で PID に任せたティックは含まない。pid の run には無い |
| `tracker_fallback_rate` | 追従したティック（低速で PID に任せたティックを除く）のうち、主の追従器が解けず別の制御に切り替えた割合（acados → LQR と、→ PID の合計） |
| `tracker_fallback_lqr_rate` | そのうち acados → LQR の割合 |
| `tracker_lowspeed_rate` | 全ティックのうち、速度 < 1 m/s か計画が短いため PID に任せた割合 |
| `vram_peak_mib` | 評価中の GPU メモリ使用量の最大値 [MiB]（デスクトップなどほかのプロセスを含む `nvidia-smi` の値） |

- CARLA の画質（`CARLA_QUALITY=Low`）を変えた結果は、`data` を `bench2drive-dev10-low` のように分ける。
  学習データ（Epic）と画像が違うので、Epic の結果や公表値とは比べない。

## 停止線の制約（C4、オフライン）

`traffic_rollout.py` の結果（track `stop_offline_raw` = 制約なし、`stop_offline_constrained` = 制約あり）。
計画が停止標識・信号（nuScenes に色が無いので全部赤とみなす）の停止領域に入るフレームが対象。

| 指標 | 定義 |
|---|---|
| `stop_scenes` | 対象のフレーム数 |
| `stop_scenes_feasible` | そのうち、現在速度から追従器の最大減速（4 m/s²）で停止点までに止まれるフレーム数（v0²/(2·4) ≤ s_stop） |
| `stop_violations` / `stop_violations_feasible` | 追従器で走った経路が計画の 3 秒以内に停止領域に入ったフレーム数（全部 / 止まれるフレームだけ） |
| `stop_error_abs_mean_feasible` / `stop_error_abs_max_feasible` | 止まれるフレームでの、走り終えた位置（経路に沿った距離）と停止点（停止領域の手前 1 m）の差の絶対値の平均 / 最大 [m] |
