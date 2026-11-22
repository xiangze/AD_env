# AD_env 評価環境マップ

> 対象: `xiangze/AD_env` ブランチ `withb2dzoo`（96e9fa3）／ 2026-11-20 時点
> 出典: `docker-compose.yml`, `compose.*.yml`, `Makefile`, `Makefile.*`

E2E プランナ（UniAD / VAD ほか）と制御（acados・LQR・PID）を、開ループと閉ループの両方で評価するための 5 系統のコンテナ構成。
どのコンテナがどのデータを読み、どのコマンドで動くかをまとめた。

- `data/` = `${HOST_DATA_ROOT}`（既定 `/mnt/data`）
- `ckpts/` = `${HOST_CKPT_DIR}`（既定 `/mnt/ckpts`）
- GPU は 1 枚（RTX 3080 Ti）を全コンテナで共有する。重い評価は系統ごとに順番に回す。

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
    acados["acados<br/>Dockerfile.acados<br/>run_cosim.py --controller acados | lqr"]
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

  uniad2 -- "make export-plan-uniad" --> plans
  vad -- "make export-plan-vad" --> plans
  plans --> acados --> control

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
| WorldEngine | `docker-compose.yml` のみ | `Makefile` | algengine, simengine-head/worker, tensorboard | algengine / simengine |
| 旧 CARLA | + `compose.multimodel.yml` | `Makefile`（eval-closedloop） | hydranext, carla-server | `Dockerfile.closedloop`, carlasim/carla |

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
2. `make export-plan-uniad` — 計画軌道を plans/ へ書き出し（VAD は `export-plan-vad`）
3. `make acados-gen` — OCP ソルバ生成（初回のみ）
4. `make cosim-uniad` — acados で追従（LQR は `cosim-uniad-lqr`）
5. `make cosim-report` — solve 率・飽和率の要約（比較は `cosim-compare`）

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
5. 閉ループ評価は名前の衝突で実行できない（注意点 1）

---

## 5. 現ブランチで動かない・つながっていない箇所

Makefile と compose を読んで見つけたもの（実行はしていない）。

1. **`eval-closedloop` と `eval-vad` が Makefile 内で 2 回定義されている**
   make は後の定義を使う（`overriding recipe` 警告）。`make eval-closedloop` は WorldEngine の閉ループ評価ではなく旧 Hydra-NeXt 構成（hydranext + carla-server）を起動し、WorldEngine 版は実行できない。WorldEngine 版を `eval-worldengine-closedloop` などに改名し、Hydra-NeXt は `make b2d-eval ALGO=hydranext` に寄せるとよい。
2. **`Dockerfile.acados` が存在しないファイルを COPY している**
   `uniad_vad_acados_mpc.py` がリポジトリに無いため `make build-acados` が失敗し、acados 版も LQR 版も `cosim-*` が全部止まる（`acados-gen` もこのモジュールを import する）。
3. **`export-plan-vad` が未定義の変数 `SD_COMPOSE` を使っている**
   `SD_COMPOSE` は include されていない `Makefile.sparsedrive` にしか無いので空に展開され、コマンドが `--env-file …` から始まって失敗する。
4. **計画軌道の書き出しがまだつながっていない**
   UniAD / VAD には `DUMP_PLAN` フックが入っていない（Makefile.acados のコメント通り）。また cp 元の `/mnt/data/work_dirs/uniad/plan.npz` と `/mnt/data/work_dirs/vad/plan.npz` は、uniad2 の work_dirs（名前付きボリューム）、vad の work_dirs（`./work_dirs/vad`）のどちらとも一致しない。
5. **GPU は 1 枚を全コンテナで共有している**
   CARLA 閉ループでは CARLA（2〜4 GB）とモデルが同じ GPU に載る。他の系統のコンテナで推論中は避け、まず UniAD-Tiny と dev10 で確かめる。
