# plan.npz の仕様

E2E プランナ（UniAD / VAD / SparseDrive / SparseDriveV2）の将来軌道を、追従制御（replay・rollout）や
NAVSIM の再採点に渡すためのファイル。1 ファイルに T フレーム分の計画が入る。

検証関数は `src/adenv/plan_npz.py`（`validate_plan_arrays` / `load_plan_npz` / `save_plan_npz`）。
書く側は `save_plan_npz`、読む側は `load_plan_npz` を使い、仕様に合わないファイルは `ValueError` で弾く。

## キー

| キー | 必須 | 形 | 型 | 単位・意味 |
|---|---|---|---|---|
| `waypoints` | ○ | `(T, M+1, 2)` | float | 各フレームの計画点 [m]。座標は**そのフレームの自車位置が原点の制御座標系（X 前方・Y 左）**。先頭 `[:, 0]` は現在位置 `(0, 0)`。`M ≥ 1`、`T ≥ 1` |
| `v` | | `(T,)` | float | 現在速度 [m/s]（≥ 0） |
| `token` | | `(T,)` | str | サンプルのトークン（nuScenes の sample token、NAVSIM の token）。無いときは空文字でよい |
| `command` | | `(T,)` | int | 走行コマンド。0: 右、1: 左、2: 直進、-1: 不明 |
| `dt_wp` | | スカラー | float | 計画点の間隔 [s]（> 0）。無ければ 0.5 s とみなす（UniAD / VAD / Bench2Drive / NAVSIM はどれも 0.5 s） |
| `poses` | | `(T, M, 3)` | float | `[x, y, heading]`（NAVSIM の Trajectory.poses）。あるときは `poses[:, :, :2]` が `waypoints[:, 1:]` と一致すること |

上の表に無いキーは入れてもよい（読む側は無視する）。

## 値の約束

- すべての数値は有限（NaN・inf は不可）。参照軌道生成と同じく、入力で弾く（docs/reference_diff.md の「決定」）。
- `waypoints[:, 0]` は `(0, 0)`（許容誤差 1e-6）。原点を含まないファイルは `load_plan_npz(..., require_origin=False)` を明示したときだけ読める。
- 点の時刻は `k * dt_wp`（k = 0..M）。追従器の予測ホライズン Tf とは別の量で、Tf が計画より長いときは参照軌道生成が外挿する。
- 速度 `v` が無いとき、読む側は最初の区間の長さ ÷ `dt_wp` で推定する（run_cosim.py・rollout_tracking.py）。

## 座標系の変換（書く側の責任）

| 元 | 元の座標系 | 変換 |
|---|---|---|
| UniAD / VAD / SparseDrive（nuScenes） | LiDAR 座標 `[x 右, y 前]` | `[X, Y] = [y, -x]`（`extract_plan.py --frame lidar`、既定） |
| SparseDriveV2（NAVSIM） | 自車ローカル `[x 前, y 左, heading]` | そのまま（`navsim_plan_io.poses_to_plan_npz`） |
| Bench2Drive の waypoints | `[x 右, y 前]` | plan.npz には書かない（CARLA 閉ループは `trajectory_tracker.b2d_to_mpc` で直接変換） |

## 書く側・読む側

| ファイル | 役割 | 使う関数 |
|---|---|---|
| `src/tools_cosim/extract_plan.py` | 書く（UniAD / VAD / SparseDrive の結果 pkl から） | `save_plan_npz` |
| `src/tools_cosim/navsim_plan_io.py` | 書く・読む（NAVSIM） | `save_plan_npz` / `load_plan_npz` |
| `src/control/run_cosim.py` | 読む（replay） | `load_plan_npz` |
| `src/tools_cosim/rollout_tracking.py` | 読む（rollout） | `load_plan_npz` |

`src/tools_cosim/dump_plan.py`（git で追跡されていない）は原点を含まない古い形式（`waypoints` だけ）を書く。この仕様には合わないので、新しく使わないこと。

## 例

```python
# adenv は src/adenv にある（src/ を sys.path に入れる。pytest ではルートの conftest.py が入れる）
from adenv.plan_npz import load_plan_npz, save_plan_npz

save_plan_npz("plan.npz", waypoints=wps, v=speeds, token=tokens, command=cmds, dt_wp=0.5)
plan = load_plan_npz("plan.npz")      # dict: waypoints, v, token, command, dt_wp, poses（無いキーは None。dt_wp は既定 0.5）
```

## 履歴

- 2026-12-02（B5）: 実際に使われていた形式をそのまま仕様にした（AGENTS.md の旧記述 `tokens` / `dt` は、実際のキー `token` / `dt_wp` に合わせる）。
