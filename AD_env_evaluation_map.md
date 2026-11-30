# AD_env 評価環境マップ

> 対象: `xiangze/AD_env` ブランチ `withb2dzoo`（96e9fa3 + master 59a39be + cosim/GPU チェック修正 + SparseDrive/V2 協調シミュレーション + 複数 GPU 割り当て）／ 2026-11-26 時点
> 出典: `docker-compose.yml`, `compose.*.yml`, `Makefile`, `Makefile.*`

E2E プランナ（UniAD / VAD ほか）と制御（acados・LQR・PID）を、開ループと閉ループの両方で評価するための 5 系統のコンテナ構成。
どのコンテナがどのデータを読み、どのコマンドで動くかをまとめた。

- `data/` = `${HOST_DATA_ROOT}`（既定 `/mnt/data`）
- `ckpts/` = `${HOST_CKPT_DIR}`（既定 `/mnt/ckpts`）
- GPU はサービスごとに `.env` の `GPU_*` 変数で割り当てる（既定はすべて GPU 0 = 1 枚を共有）。
  GPU を使う評価・学習ターゲットは、開始前に `gpu-check` が「同じ GPU を使う他コンテナの計算」と空きメモリを確認する（`make gpu-status` で状況表示）。
  GPU が複数あれば系統ごとに分けられる（6 章）。

---

## 1. コンテナ構成とデータの流れ

```mermaid
flowchart LR
  %% ---------- ホストのデータ ----------
  subgraph HOST["ホストのデータ（bind mount 元）"]
    direction TB
    D1["data/nuscenes (ro)<br/>data/infos/{uniad,vad,sparsedrive}<br/>data/others<br/>ckpts/{uniad,vad,sparsedrive}"]
    D2["data/cosim/plans → /data/plans (ro)<br/>data/cosim/control → /out"]
    D3["data/openscene (ro)<br/>data/navsim_exp<br/>ckpts/sparsedrivev2 (ro)"]
    D4["data/carla/0.9.15（CARLA 本体）<br/>data/b2d_eval（結果）<br/>ckpts/b2dzoo, ckpts/hydranext (ro)<br/>./closedloop (ro・ライブ編集)"]
    D5["data/nuscenes, data/nuplan<br/>WorldEngine/data/{alg,sim}_engine<br/>work_dirs, logs（named volume）"]
  end

  %% ---------- nuScenes 開ループ ----------
  subgraph OPEN["nuScenes 開ループ評価<br/>docker-compose.yml + compose.multimodel.yml"]
    uniad2["uniad2<br/>Dockerfile.uniad2<br/>py3.9 · mmcv 1.6.2"]
    vad["vad<br/>Dockerfile.vad<br/>py3.8 · cu111 · torch 1.9.1"]
    sparsedrive["sparsedrive<br/>Dockerfile.sparsedrive"]
    b2dnusc["b2d-nusc（step 3, profile: nuscenes）<br/>image b2dzoo（統合 mmcv）"]
  end

  %% ---------- E2E × 制御 ----------
  subgraph COSIM["E2E × 制御（開ループ・オフライン）<br/>+ compose.acados.yml"]
    plans[("data/cosim/plans/*_plan.npz")]
    acados["acados<br/>Dockerfile.acados<br/>run_cosim.py（replay）<br/>rollout_tracking.py（計画を走らせる）<br/>--controller acados | lqr"]
    control[("data/cosim/control/*.csv")]
  end

  %% ---------- NAVSIM ----------
  subgraph NAVSIM["NAVSIM（非反応型シミュレーション）<br/>+ compose.sparsedrivev2.yml"]
    sv2["sparsedrivev2<br/>Dockerfile.sparsedrivev2 (conda py3.9)<br/>navsim devkit 同梱 · PDMS / EPDMS"]
  end

  %% ---------- CARLA 閉ループ ----------
  subgraph CARLA["CARLA 閉ループ（Bench2Drive）<br/>+ compose.b2dzoo.yml"]
    b2dzoo["b2d-zoo<br/>Dockerfile.b2dzoo → b2dzoo<br/>UniAD / VAD · CARLA を内部で起動"]
    b2dhn["b2d-hydranext<br/>同じ image b2dzoo<br/>Hydra-NeXt · CARLA を内部で起動"]
    b2dcarla["b2d-carla（profile: external-carla）<br/>CARLA_EXTERNAL=1 の時だけ"]
    hnold["hydranext（旧）<br/>Dockerfile.closedloop"]
    carlaold["carla-server（旧）<br/>carlasim/carla:0.9.15"]
  end

  %% ---------- WorldEngine ----------
  subgraph WE["WorldEngine（3DGS 再構成シミュ + RL）<br/>docker-compose.yml"]
    alg["algengine<br/>Dockerfile.algengine<br/>RL fine-tune · eval-openloop"]
    simh["simengine-head<br/>Ray head · 8265 / 6379"]
    simw["simengine-worker<br/>Ray worker"]
    tb["tensorboard :6006<br/>ray-dashboard-proxy :8080"]
  end

  D1 --> OPEN
  D2 --> COSIM
  D3 --> NAVSIM
  D4 --> CARLA
  D5 --> WE

  uniad2 -- "make export-plan-uniad（--out pkl → extract_plan.py）" --> plans
  vad -- "make export-plan-vad（--out pkl → extract_plan.py）" --> plans
  sparsedrive -- "make export-plan-sparsedrive" --> plans
  sv2 -- "make export-plan-sv2（navsim_cosim.py export）" --> plans
  plans --> acados --> control
  control -. "make score-sv2-tracked（追従後軌跡を PDMS で再採点）" .-> sv2

  b2dhn -. "CARLA_EXTERNAL=1（任意）" .-> b2dcarla
  b2dzoo -. "CARLA_EXTERNAL=1（任意）" .-> b2dcarla
  hnold -. "接続しない（評価器が CARLA を自前起動）" .-x carlaold

  simw -- Ray --> simh
  alg <--> simh
```

各 CARLA コンテナの内部では、Bench2Drive 評価器 → E2E agent → TrajectoryTracker → CARLA（同じコンテナ内）の順に動く。

---

## 2. E2E ＋ 制御：開ループと閉ループの違い

### 開ループ（ログ再生 ＋ オフライン追従）

```mermaid
flowchart LR
  log["nuScenes ログ<br/>6 カメラ + CAN bus<br/>自車軌跡 = 正解"] --> planner["E2E プランナ<br/>UniAD / VAD / SparseDrive"]
  planner --> m1["開ループ指標<br/>L2 誤差 · 衝突率 · NDS など"]
  planner -- "export-plan-*" --> npz[("plan.npz<br/>将来軌道")]
  npz --> trk["追従制御<br/>run_cosim.py<br/>acados | lqr"]
  trk --> m2["制御トレース<br/>solve 率 · 飽和率 · a, δ"]
  log -. "次フレームもログのまま" .-> log
```

制御の結果は車両に戻らない。計画の質と、計画を制約内で追従できるかは分かるが、追従誤差が運転に与える影響は分からない。

### 閉ループ（CARLA ＋ Bench2Drive）

![](img/open_and_closeloop.png)

```mermaid
flowchart LR
  carla["CARLA 0.9.15<br/>Bench2Drive ルート（dev10 / 220）"] -- センサ --> planner["E2E プランナ<br/>UniAD / VAD / Hydra-NeXt<br/>ad_*_agent.py"]
  planner -- "waypoints（6 点 × 0.5 s）" --> tracker["TrajectoryTracker<br/>B2D_CONTROLLER = pid | lqr | simple | acados<br/>縦方向は既定で PID"]
  tracker -- "steer / throttle / brake（20 Hz）" --> carla
  carla -. "評価器が採点" .-> metric["閉ループ指標<br/>DS · SR · efficiency · smoothness"]
```

追従誤差が次の観測を変えるので、同じプランナでも追従器の違いがスコアに出る（`make b2d-matrix` で pid / lqr を並べて比較）。

### 評価の現実度（下ほど閉ループに近い）

| 段階 | 系統 | コンテナ | 評価のしかた |
|---|---|---|---|
| 1 | nuScenes 開ループ | uniad2 · vad · sparsedrive | ログに対する L2・衝突率 |
| 2 | 開ループ + オフライン追従 | acados（run_cosim.py） | 計画軌道を追従器に通し、solve 率・飽和率を見る |
| 3 | NAVSIM 非反応型 | sparsedrivev2 | ログから 4 秒先を非反応型にシミュレーションして PDMS / EPDMS |
| 4 | WorldEngine 3DGS | simengine · algengine | 3DGS 再構成シーンで rollout・RL |
| 5 | CARLA 閉ループ | b2d-zoo · b2d-hydranext | 交通・信号ありの完全シミュレーションで DS / SR |

---

## 3. compose と Makefile の対応

ベースの `docker-compose.yml` に系統ごとの compose ファイルを `-f` で重ねる。ターゲットは Makefile 本体か、そこから include される Makefile にある。

| 系統 | compose（-f で重ねる） | Makefile | サービス | Dockerfile → image |
|---|---|---|---|---|
| nuScenes 開ループ | `docker-compose.yml` + `compose.multimodel.yml` | `Makefile`（multimodel 節） | uniad2, vad, sparsedrive | uniad2 / vad / sparsedrive |
| E2E × 制御 | + `compose.acados.yml` | `Makefile.acados`, `Makefile.acados.lqr-additions.mk` | acados | `Dockerfile.acados` → acados-mpc |
| NAVSIM | + `compose.sparsedrivev2.yml` | `Makefile.sparsedrivev2`（sv2-*） | sparsedrivev2 | `Dockerfile.sparsedrivev2` |
| CARLA 閉ループ | + `compose.b2dzoo.yml` | `Makefile.b2dzoo`（b2d-*） | b2d-zoo, b2d-hydranext, b2d-carla\*, b2d-nusc\* | `Dockerfile.b2dzoo` → b2dzoo（4 サービス共通） |
| GPU チェック | （compose なし・ホストで実行） | `Makefile.gpucheck`（gpu-check-*, gpu-status） | — | `scripts/gpu_precheck.py` |
| WorldEngine | `docker-compose.yml` のみ | `Makefile` | algengine, simengine-head/worker, tensorboard | algengine / simengine |
| 旧 CARLA | + `compose.multimodel.yml` | `Makefile`（eval-closedloop-legacy） | hydranext, carla-server | `Dockerfile.closedloop`, carlasim/carla |

\* は profile 指定時だけ起動する（`external-carla`、`nuscenes`）。

---

## 4. コマンド早見表

ホストのリポジトリ直下で、上から順に実行する。

### nuScenes 開ループ（uniad2 · vad · sparsedrive）

1. `make prep-uniad` — info pkl 生成（prepare_data.sh）
2. `make eval-uniad` — uniad2 で uniad_dist_eval.sh（1 GPU）
3. `make eval-vad` — vad で tools/test.py `--launcher none`
4. `make eval-sparsedrive` — sparsedrive で tools/test.py
5. `make eval-all-openloop` — 3 モデルまとめて

### E2E × 制御（開ループ協調: uniad2 / vad → acados）

1. `make build-acados` — acados イメージ
2. `make export-plan-uniad` — UniAD を `--out` 付きで評価し、`tools_cosim/extract_plan.py` で plans/uniad_plan.npz に変換（VAD は `export-plan-vad`）
3. `make acados-gen` — OCP ソルバ生成（初回のみ）
4. `make cosim-uniad` — acados で追従（LQR は `cosim-uniad-lqr`）
5. `make cosim-report` — solve 率・飽和率の要約（比較は `cosim-compare`）

### E2E × 制御: SparseDrive / SparseDriveV2

SparseDrive（nuScenes 開ループ）は UniAD/VAD と同じ手順。

1. `make export-plan-sparsedrive` — SparseDrive を `--out` 付きで評価し、plans/sparsedrive_plan.npz に変換
2. `make cosim-sparsedrive` — acados で追従（LQR は `cosim-sparsedrive-lqr`）

SparseDriveV2（NAVSIM v1。先に `make sv2-cache-test sv2-metric-v1`）は、計画を追従器で走らせた軌跡を PDM スコアにかけ直せる。

1. `make export-plan-sv2` — `navsim_cosim.py export` で navtest の計画（8 点 × 0.5 s）を plans/sv2_plan.npz に保存
2. `make cosim-sv2-lqr` — 1 フレーム目の制御入力の replay（acados は `cosim-sv2`、`--Tf 4.0`）
3. `make rollout-sv2 CTRL=lqr` — 計画の 4 秒を制御周期 0.1 s で走らせ、軌跡を control/sv2_tracked_lqr.npz に
4. `make score-sv2-tracked CTRL=lqr` — 計画と追従後軌跡を同じトークンで PDMS 採点し、差分を control/sv2_score_lqr.json に
5. `make cosim-summary` — control/ の replay・rollout・PDMS を 1 つの表に（3〜4 は `make cosim-sv2-all CTRL=lqr` で通し）

### NAVSIM（sparsedrivev2）

1. `make sv2-build sv2-weights` — イメージ + 重み・anchor
2. `make sv2-data SV2_SPLITS="maps test"` — OpenScene を整形して配置
3. `make sv2-cache-test` — データキャッシュ
4. `make sv2-metric-v1` — メトリックキャッシュ（v2 は `sv2-metric-v2`）
5. `make sv2-eval-v1` — PDMS（v2 は `sv2-eval-v2` で EPDMS）

### CARLA 閉ループ（b2d-zoo · b2d-hydranext）

1. `make b2d-build` — submodule 初期化 + 2 ツリー分の CUDA ops
2. `make b2d-carla b2d-weights` — CARLA 本体 + B2D 学習済み重み
3. `make b2d-verify` — CUDA op・CARLA・Vulkan・重みロード確認
4. `make b2d-eval ALGO=uniad_tiny CONTROLLER=lqr` — `ROUTES=dev10`（既定）/ `220` / xml
5. `make b2d-matrix ALGOS="uniad_tiny vad hydranext"` — 全組合せ → `make b2d-compare`

統合 mmcv の再現検証（step 3）: `make b2d-nusc-uniad` / `make b2d-nusc-vad`

### WorldEngine（algengine · simengine-*）

1. `make up-algengine up-simengine` — AlgEngine + Ray クラスタ
2. `make train-rl` — AlgEngine で RL fine-tune
3. `make rollout` — SimEngine で rollout
4. `make eval-openloop` — AlgEngine の開ループ評価
5. `make eval-worldengine-closedloop` — SimEngine の閉ループ評価（`make eval-closedloop` は系統の選び方を表示するだけ）

---

## 5. 以前の不具合と対応

96e9fa3 時点で見つかった不具合と、その対応。

| # | 不具合 | 対応 |
|---|---|---|
| 1 | `eval-closedloop` と `eval-vad` が Makefile 内で 2 回定義され、後の定義が使われていた（WorldEngine の閉ループ評価が実行できなかった） | WorldEngine 版を `eval-worldengine-closedloop`、旧 Hydra-NeXt 版を `eval-closedloop-legacy`、base compose の VAD 版を `eval-vad-base` に改名。`eval-closedloop` は系統の選び方を表示して終了する |
| 2 | `Dockerfile.acados` が存在しない `uniad_vad_acados_mpc.py` を COPY していた | master 59a39be で追加済み（withb2dzoo に取り込み） |
| 3 | `export-plan-vad` が未定義の `SD_COMPOSE` を使っていた | `PLAN_COMPOSE`（`docker-compose.yml + compose.multimodel.yml`）に変更 |
| 4 | 計画軌道の書き出し（`DUMP_PLAN` フック）が無く、cp 元パスもマウント先と不一致 | 上流コードは変えず `tools/test.py --out` の pkl を `tools_cosim/extract_plan.py` で npz に変換。取り出しは `docker compose cp` で、work_dirs のマウント方式に依存しない |
| 5 | GPU 1 枚を全コンテナで共有していて、別系統の評価と重なると OOM や大幅な低速化が起きる | 1 枚の場合: `scripts/gpu_precheck.py` + `Makefile.gpucheck` が、GPU を使うターゲットの前に、同じ GPU での他コンテナの計算・自コンテナに残ったプロセス・空きメモリ（既定 4000 MiB、CARLA 閉ループは 8000 MiB）を確認して止める（`GPU_CHECK_FORCE=1` で警告のみ、`GPU_CHECK=0` で無効）。複数枚の場合: `GPU_*` 変数で系統ごとに別の GPU を割り当てられる（6 章） |

`extract_plan.py` は UniAD/VAD の LiDAR 座標系 [x 右, y 前] を run_cosim.py の [前, 左] に変換し、
先頭に現在位置 (0,0) を足す（`--Tf 3.0` で 0.5 s 間隔の 6 点に正しく対応させるため）。

---

## 5.1 nuScenes 開ループの info の置き場所

info（pkl）は `make prep-<model>`（`prepare_data.sh`）がモデル別に作り、評価・計画書き出しは全部同じ場所を読む。

| モデル | ホスト | コンテナ |
|---|---|---|
| UniAD | `data/infos/uniad/`（+ `data/others/` に motion anchor） | `/workspace/UniAD/data/infos`, `data/others` |
| VAD | `data/infos/vad/` | `/workspace/VAD/data/infos`（config の読み先は `VAD_TEST_OPTS` で変更） |
| SparseDrive | `data/infos/sparsedrive/` | `/workspace/SparseDrive/data/infos` |

以前は `docker-compose.yml` が UniAD の `data/infos` に `./data/uniad_infos/infos` と `/mnt/data/infos` を二重にマウントし、
`prepare_data.sh` は compose.multimodel.yml なしで動いていたため、作った pkl と `export-plan-uniad` が読む場所が食い違っていた。
`make prep-uniad` / `prep-vad` は旧配置（`data/infos/*.pkl`、`./data/uniad_infos/`、`data/nuscenes/vad_*.pkl`）にある pkl を新しい場所にコピーする。

## 6. 複数 GPU の割り当て

各サービスの GPU は `.env` の変数で決まる。値はホストの GPU 番号（`nvidia-smi` の index）で、カンマ区切りで複数枚、`all` で全部。
compose は同じ値を `NVIDIA_VISIBLE_DEVICES` と deploy の `device_ids` の両方に入れるので、コンテナには割り当てた GPU だけが 0 番から振り直されて見える。

| 変数 | サービス | 旧変数（新変数が空のとき使う） |
|---|---|---|
| `GPU_UNIAD2` | uniad2 | （`UNIAD_GPUS` は廃止） |
| `GPU_VAD` | vad | `VAD_GPUS` |
| `GPU_SPARSEDRIVE` | sparsedrive | `SPARSE_GPUS` |
| `GPU_SPARSEDRIVEV2` | sparsedrivev2 | `SPARSEV2_GPUS` |
| `GPU_B2D` | b2d-zoo, b2d-hydranext, b2d-carla, b2d-nusc | `B2D_GPUS` |
| `GPU_ALGENGINE` | algengine | （`ALGE_GPUS` は廃止） |
| `GPU_SIMENGINE` | simengine-head / worker（Ray の GPU 数は `RAY_NUM_GPUS`） | （`SIME_GPUS` は廃止） |
| `GPU_LEGACY_CL` | hydranext, carla-server（旧構成） | `CL_GPUS` |

```bash
make gpu-layout                      # いまの割り当てを表示し、存在しない GPU 番号を NG にする
make gpu-layout-suggest GPUS_N=2     # GPU 2 枚向けの GPU_* の例（.env に貼る）
make gpu-status                      # GPU ごとの空きメモリと、使っているコンテナ
```

- **2 枚の例**: CARLA 閉ループと NAVSIM を GPU 0、nuScenes 開ループと WorldEngine を GPU 1 に分ける（`gpu-layout-suggest` の出力）。
  別の GPU で動いている評価は `gpu-check` が止めないので、系統をまたいで並行に回せる。
- **CARLA 閉ループで 2 枚使う**: `GPU_B2D=0,1` にして `make b2d-eval ALGO=vad MODEL_GPU=0 CARLA_GPU=1`。
  モデル（CUDA）はコンテナ内 0 番、CARLA の描画（Vulkan）は 1 番に分かれる（`.env` の `B2D_MODEL_GPU` / `B2D_CARLA_GPU` でも指定できる）。
- **学習を複数枚で**: `GPU_UNIAD2=0,1,2,3` のように割り当て、学習ターゲットのプロセス数（`N_GPUS` / `FT_GPUS`）もそろえる。
- 以前の `UNIAD_GPUS` / `ALGE_GPUS` / `SIME_GPUS` はコンテナ内の `CUDA_VISIBLE_DEVICES` で、既定の `SIME_GPUS=4,5,6,7` は GPU 1 枚の環境では何も見えなかった。新変数に置き換えた。
