# 参照軌道生成 4 実装の違い（TODO.md B3）

追従制御器に渡す参照軌道 `(N+1, 4) [X, Y, ψ, v]` を計画の点列から作る処理が、4 か所に別々に実装されている。
B3 では各実装の現在の出力を golden として固定し（`tests/golden/reference_<impl>.npz`、生成時のコミット ab5fce4）、
ここに実装間の違いをまとめる。**どれを正とするかはまだ決めていない（人間が決める）。**

## 4 つの実装

| 名前 | 場所 | 使われる場面 | 入力 | 時間軸 |
|---|---|---|---|---|
| acados_mpc | `src/control/uniad_vad_acados_mpc.plan_to_reference(wp, N, Tf, v)` | replay（`run_cosim.py --controller acados`） | X 前・Y 左、原点を含む点列 | 点列を `[0, Tf]` に等間隔で並べる |
| lqr | `src/control/lqr_tracker.plan_to_reference(wp, N, Tf, v)` | replay（`run_cosim.py --controller lqr`） | 同上 | 同上 |
| b2d | `closedloop/team_code/trajectory_tracker.plan_to_reference(wp, n, wp_dt, v)` | CARLA 閉ループ（`TrajectoryTracker`） | B2D 座標（x 右・y 前）、原点を含まない | 原点を足し、`wp_dt × 点数` に並べる（Tf の引数は無い） |
| rollout | `src/tools_cosim/rollout_tracking.reference(PlanCurve(pts, dt), t0, N, Tf, ψ)` | rollout（`rollout_tracking.py`。acados と LQR のどちらで走らせるときもこちらを使う） | X 前・Y 左、原点を含む点列 | 計画を時刻の関数として補間し、`t0` から `Tf` 先まで切り出す。終点より先は最後の区間の速度で外挿 |

acados_mpc と lqr は、**参照軌道を作る関数 `plan_to_reference` だけ**が同じコード（lqr_tracker.py の docstring にも「acados 版と同一」とあるコピー）で、golden も全ケースで完全に一致する。**制御器そのものは別物**: acados は Tf 先までの参照全体を使い、入力の制約を最適化の中で守る非線形 MPC。LQR は参照の先頭で線形化した離散 Riccati のゲイン 1 本だけを使い、出た入力を後から切り詰める（A5 の rollout でも誤差が違う）。

### 用語

- **Tf**: 追従器が先を見る時間 [s]（予測ホライズン）。参照は Tf を N 区間に分けた N+1 点（1 区間 Tf/N 秒）。ただし acados_mpc / lqr は Tf を「計画の点列を並べる時間幅」にも使っている（下の「計画より長い Tf」を参照）。
- **unwrap**: `atan2` は角度を (−π, π] に収めるので、±π をまたぐ旋回では値が 2π 跳ぶ。unwrap はこの 2π の段差を足し戻して角度の列を連続にする操作で、結果は ±π の外に出ることがある（±π の中に収めるのは逆の wrap）。

## 違いのまとめ

| 項目 | acados_mpc / lqr | b2d | rollout |
|---|---|---|---|
| 先頭の速度 `v[0]` | 現在速度 `v` で上書き | 現在速度で上書き | 上書きしない（計画の差分から求めた速度のまま） |
| ψ の巻き戻し（unwrap） | しない（±π をまたぐと 2π 跳ぶ） | する | する（さらに現在の向き ψ の近くにそろえる） |
| 停止中（速度 ≈ 0）の ψ | `atan2(0, 0) = 0` になる（向きが 0 に戻る） | 同左 | 直前の向きを保つ（速度 < 0.05 m/s） |
| 計画より長い Tf を頼んだとき | 計画を Tf に**引き伸ばす**（速度が下がる） | Tf を指定できない（常に計画の長さ） | 終点の先を**外挿する** |
| 途中に NaN があるとき | NaN が 8 / 21 行に広がる | 11 / 21 行に広がる（unwrap で広がる） | 11 / 21 行 |

## ケース別の数値（golden 同士の最大絶対差）

ケースの定義は `tests/golden/cases.py`（計画は 0.5 s 刻み、N = 20）。特に指定がなければ Tf は計画の長さ（6 区間なら 3.0 s）。
差が 1e-15 程度のものは浮動小数点の丸めで、実質同じ。

#### lqr vs acados_mpc（最大絶対差）

| case | X | Y | psi | v |
|---|---|---|---|---|
| arc_then_stop | 0 | 0 | 0 | 0 |
| contains_nan | 0 | 0 | 0 | 0 |
| few_waypoints | 0 | 0 | 0 | 0 |
| hard_decel | 0 | 0 | 0 | 0 |
| horizon_mismatch | 0 | 0 | 0 | 0 |
| left_arc | 0 | 0 | 0 | 0 |
| noisy_left_arc | 0 | 0 | 0 | 0 |
| right_arc | 0 | 0 | 0 | 0 |
| stop_then_go | 0 | 0 | 0 | 0 |
| stopped | 0 | 0 | 0 | 0 |
| straight | 0 | 0 | 0 | 0 |
| tight_left_arc | 0 | 0 | 0 | 0 |
| u_turn | 0 | 0 | 0 | 0 |

#### b2d vs acados_mpc（最大絶対差）

| case | X | Y | psi | v |
|---|---|---|---|---|
| arc_then_stop | 0 | 0 | 0 | 4.44e-16 |
| contains_nan | 0 | 0 | NaN の位置が違う | 0 |
| few_waypoints | 0 | 0 | 0 | 0 |
| hard_decel | 0 | 0 | 0 | 0 |
| horizon_mismatch | 8.88e-16 | 0 | 0 | 2.667 |
| left_arc | 0 | 0 | 0 | 8.88e-16 |
| noisy_left_arc | 0 | 0 | 0 | 8.88e-16 |
| right_arc | 0 | 0 | 0 | 8.88e-16 |
| stop_then_go | 0 | 0 | 0 | 0 |
| stopped | 0 | 0 | 0 | 0 |
| straight | 0 | 0 | 0 | 0 |
| tight_left_arc | 0 | 0 | 0 | 4.44e-16 |
| u_turn | 0 | 0 | 6.283 | 4.44e-16 |

#### rollout vs acados_mpc（最大絶対差）

| case | X | Y | psi | v |
|---|---|---|---|---|
| arc_then_stop | 0 | 0 | 3.356 | 0.027 |
| contains_nan | 0 | 0 | NaN の位置が違う | 0 |
| few_waypoints | 0 | 0 | 0 | 0 |
| hard_decel | 0 | 0 | 0 | 1.000 |
| horizon_mismatch | 8.000 | 0 | 0 | 2.667 |
| left_arc | 0 | 0 | 0 | 0.003 |
| noisy_left_arc | 0 | 0 | 0 | 0.012 |
| right_arc | 0 | 0 | 0 | 0.003 |
| stop_then_go | 0 | 0 | 0 | 0 |
| stopped | 0 | 0 | 0 | 0 |
| straight | 0 | 0 | 0 | 0 |
| tight_left_arc | 0 | 0 | 0 | 0.008 |
| u_turn | 0 | 0 | 6.283 | 0.074 |

#### NaN を含む行の数（contains_nan）

| impl | NaN 行 / 21 |
|---|---|
| acados_mpc | 8 |
| lqr | 8 |
| b2d | 11 |
| rollout | 11 |

## 差が大きいケースの中身

- **hard_decel（v[0]）:** 計画の最初の区間は 8 m/s、現在速度は 9 m/s。acados_mpc / lqr / b2d は `v[0] = 9`、rollout は `v[0] = 8`。円弧のケースの 0.003 m/s 程度の差も同じ理由（弦の長さから求めた速度と現在速度の差）。
- **arc_then_stop（ψ）:** 左に曲がってから停止する計画。ψ を 4 点おきに並べると（単位 rad）
  - acados_mpc / lqr / b2d: 0.200, 0.534, 1.000, **−2.356**, **0.000**, 0.000（止まった所で向きが崩れ、0 に戻る）
  - rollout: 0.200, 0.534, 1.000, 1.000, 1.000, 1.000（止まる直前の向きを保つ）
- **u_turn（ψ）:** 180° を超える左旋回。最後の点で acados_mpc / lqr は **−2.617**、b2d / rollout は **3.667**（差は 2π）。追従器が ψ の誤差を巻き直さずに使うと、反対向きに大きく切る原因になる。
- **horizon_mismatch（X, v）:** 1 s 分（2 区間、4 m）の計画に Tf = 3.0 s を頼んだ場合（`run_cosim.py` の既定値 Tf = 3.0 で短い計画を渡したときに起きる）。
  - acados_mpc / lqr: 4 m を 3 s に引き伸ばす。X は 0〜4 m、v は 1.333 m/s（`v[0]` だけ 4 m/s）。
  - b2d: Tf を指定できないので 1 s の格子のまま。X は 0〜4 m、v は 4 m/s（**時間軸が他と違う**ので、同じ行同士の比較には意味がない）。
  - rollout: 4 m/s のまま 3 s 先まで外挿する。X は 0〜12 m、v は 4 m/s。

## 実際の使われ方での影響

- nuScenes の mini で今使っている計画（7 点、0.5 s 刻み、3 s）と既定の Tf = 3.0 の組み合わせでは、計画と Tf が一致するので horizon_mismatch は起きない。
- 違いが効くのは、(1) 現在速度と計画の最初の区間の速度が違うとき（v[0]）、(2) 停止を含む計画（ψ が 0 に戻る）、(3) 大きく曲がる計画（±π をまたぐ）。(2) と (3) は acados_mpc / lqr / b2d の ψ が不連続になるので、追従器の入力が飛ぶ原因になりうる。

## 決定（2026-12-02、人間が決定）

B4 で 1 本化する参照軌道生成は、次の挙動にする。

| 項目 | 決定 | 今の実装でこれに近いもの |
|---|---|---|
| 先頭の速度 `v[0]` | 現在速度で上書きする | acados_mpc / lqr / b2d |
| ψ | unwrap して連続にする（誤差を計算するときに wrap する） | b2d / rollout |
| 停止中の ψ | 直前の向きを保つ | rollout |
| Tf | 予測ホライズンにだけ使う。計画の時間幅は点の間隔（dt）で持ち、計画が Tf に足りない分は最後の区間の速度で外挿する | rollout |
| NaN | 入力の検証で弾く（例外にする） | なし（今はどれも NaN を広げる） |

### B4 での実装（2026-12-02）

- 共通の実装は `src/adenv/control/reference.py` の `plan_reference`（と `PlanCurve`、`validate_plan`）。4 か所の関数は名前と引数を変えずにこれを呼ぶ。
- `uniad_vad_acados_mpc.plan_to_reference` と `lqr_tracker.plan_to_reference` は、計画点の間隔 `dt_wp`（既定 0.5 s）を引数に足した。`run_cosim.py` には `--dt-wp` を足した。Tf は予測ホライズンとしてだけ使う。
- NaN を含む計画は `ValueError`。CARLA の TrajectoryTracker では例外が PID への切り替えになる。`run_cosim.py` と `rollout_tracking.py` では実行が止まる。
- B3 の golden は作り直していない。決定の影響を受けない組は B3 の golden と一致すること、影響を受ける組（下表）は違うことをテストで確かめている。共通関数そのものは `tests/golden/reference_unified.npz` で固定した。

| 実装 | B3 の golden から変わるケース | 理由 |
|---|---|---|
| acados_mpc / lqr | arc_then_stop / u_turn / horizon_mismatch | 停止中は向きを保つ / unwrap / 外挿 |
| b2d | arc_then_stop | 停止中は向きを保つ |
| rollout | arc_then_stop, hard_decel, left_arc, right_arc, tight_left_arc, noisy_left_arc, u_turn（v だけ） | v[0] を現在速度で上書き |
| 全部 | contains_nan | 例外にする |

## 決めてほしいこと（B4 の前提。上の「決定」で回答済み）

1. 先頭の速度: 現在速度で上書きする（acados_mpc / lqr / b2d）か、計画の速度を使う（rollout）か。
2. ψ: unwrap する（b2d / rollout）か、しない（acados_mpc / lqr）か。
3. 停止中の ψ: 直前の向きを保つ（rollout）か、`atan2` のまま（その他）か。
4. 計画より長い Tf: 引き伸ばす（acados_mpc / lqr）か、外挿する（rollout）か、Tf を受け付けない（b2d）か。
5. NaN: 今はどれも NaN をそのまま広げる。入力の検証で弾くか（B5 の `plan.npz` 検証関数と関係する）。

B4 で共通パッケージ `src/adenv/control` に 1 本化するときは、ここで決めた挙動に合わせる。決めた挙動と違う実装の golden は変わるので、
そのときは理由を書いて golden を作り直すことになる（AGENTS.md の約束により、エージェントは自分では作り直さない）。

## 再現

```
python -m pytest -q tests/test_golden_plan_to_reference.py   # golden と比較（4 実装 × 13 ケース）
python tests/golden/diff_report.py                          # この文書の表を出す
```
