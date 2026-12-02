# Bench2DriveZoo ベースの CARLA 閉ループ評価（UniAD / VAD / Hydra-NeXt）

[Bench2DriveZoo](https://github.com/Thinklab-SJTU/Bench2DriveZoo)、そのフォークである
[Hydra-NeXt](https://github.com/woxihuanjiangguo/Hydra-NeXt)、評価器の
[Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive) を submodule として取り込み、
UniAD / VAD / Hydra-NeXt を **同じイメージ・同じ評価器・同じルート** で CARLA 閉ループ評価する。

| ステップ | 内容 | 主なファイル |
|---|---|---|
| 1. 閉ループ評価の統合 | UniAD・VAD・Hydra-NeXt を 1 イメージに統合し、1 GPU 向けの評価ランナーを用意 | `docker/b2dzoo.Dockerfile`, `compose/b2dzoo.yml`, `make/b2dzoo.mk`, `docker/b2dzoo/` |
| 2. ハイブリッド制御 | team_code の PID を LQR / MPC に差し替え、同じ評価器で比較 | `closedloop/team_code/`, `closedloop/tests/` |
| 3. mmcv 統合の検証 | 統合 mmcv で nuScenes 開ループ評価を再現し、旧スタック廃止の判断材料にする | `b2d-nusc` サービス, `make b2d-nusc-*` |

## 構成

```
AD_env/
├── Bench2DriveZoo/   submodule @498c1f7  UniAD / VAD / BEVFormer（mmcv・mmdet3d 統合版）
├── Hydra-NeXt/       submodule @3c01c8f  Bench2DriveZoo のフォーク（hydra_next head/agent を追加）
├── Bench2Drive/      submodule @7ec25d1  leaderboard + scenario_runner + 評価ツール（v0.0.4）
├── docker/b2dzoo.Dockerfile (+ .dockerignore)
├── compose/b2dzoo.yml / make/b2dzoo.mk
├── docker/b2dzoo/
│   ├── environment.yml, constraints.txt, requirements-extra.txt
│   ├── patches/patch_setup_force_cuda.py   setup.py が FORCE_CUDA=1 を見るようにする
│   ├── patches/patch_leaderboard.py        CARLA_EXTERNAL=1（外部 CARLA サーバ接続）を追加
│   └── tools/  run_closedloop.sh, summarize_closedloop.py, compare_closedloop.py,
│               download_weights.sh, install_carla.sh, verify_env.py, b2d_links.sh
└── closedloop/
    ├── team_code/  trajectory_tracker.py, ad_agent_base.py, ad_{uniad,vad,hydranext}_agent.py
    └── tests/test_tracker.py
```

### 1 イメージで 2 つのコードツリーを持つ理由

Hydra-NeXt は Bench2DriveZoo のフォークで、どちらも `mmcv` と `adzoo` という同名パッケージを持つ
（VAD head や transformer モジュールにも差分がある）。同じ Python 環境に `pip install -e` で両方を
入れることはできない。そこで次のようにしている。

- 両ツリーとも pip install せず、`python setup.py build_ext --inplace` で CUDA ops だけをビルドする。
- サービスごとに `ZOO_ROOT` と `PYTHONPATH` でどちらか一方のツリーを選ぶ（`b2d-zoo` = UniAD/VAD、`b2d-hydranext`）。
- 起動時に `b2d_links.sh` が、Bench2Drive の期待する配置へシンボリックリンクを張る
  （`Bench2Drive/Bench2DriveZoo -> 選択ツリー`、`leaderboard/team_code/*`）。
  リンクはコンテナ層にあるので、2 つのサービスは互いに干渉しない。

これで、従来の `Dockerfile.closedloop`（Hydra-NeXt 専用）が担っていた役割もこのイメージで賄える。

### CARLA の扱い（既存 compose/multimodel.yml の構成からの変更点）

- Bench2Drive の `leaderboard_evaluator.py` は、**自分で `CarlaUE4.sh` を起動してから** localhost に接続する。
  以前の `carla-server` サービス + `CARLA_HOST` 環境変数という構成は、未改造の評価器では使われていなかった（B6 で削除）。
  本構成では、公式と同じく評価コンテナ内で CARLA を起動する（クラッシュ時の再起動も評価器と
  `run_closedloop.sh` が行う）。
- UE4 は root では起動しないため、実行ユーザは非 root（`b2d`、UID はビルド時にホストの `id -u` に合わせる）。
- CARLA 本体（約 20 GB、AdditionalMaps 込み）はイメージに含めず、ホストの
  `${HOST_DATA_ROOT}/carla/0.9.15` を `/opt/carla` にマウントする（`make b2d-carla` で導入）。
  Python クライアントは cp38 の `carla==0.9.15` wheel を使い、`PythonAPI/carla/agents` はマウントから読む。
- 外部 CARLA サーバに繋ぎたいときは `CARLA_EXTERNAL=1`（`b2d-carla` サービスを自動起動）。ビルド時の
  パッチで評価器に分岐を足している。この場合、CARLA がクラッシュしても評価器は再起動できない。

### 閉ループ評価にデータセットは不要

閉ループ評価では CARLA がシーンを生成するので、Bench2Drive データセット（数百 GB）は要らない。
必要なのは CARLA・重み・ルート XML（submodule に同梱）だけ。データセットが要るのは
Bench2Drive 上での学習と開ループ評価のときで、本構成ではまだ扱っていない。

## 使い方

```bash
# .env: HOST_DATA_ROOT / HOST_CKPT_DIR は既存のもの。追加分は .env.example の B2D_* を参照
make b2d-build            # submodule 初期化 + イメージ（2 ツリー分の CUDA ops ビルドで 1 時間前後）
make b2d-carla            # CARLA 0.9.15 + AdditionalMaps
make b2d-weights          # HF: rethinklab/Bench2DriveZoo, Zzxxxxxxxx/HydraNeXt
make b2d-verify           # CUDA op（CUDA vs PyTorch 実装）、CARLA、Vulkan、モデルの構築と重みの strict load
make b2d-test             # トラッカのテスト（CARLA・GPU 不要）

make b2d-eval ALGO=uniad_tiny                     # dev10（10 ルート）、PID（上流と同じ挙動）
make b2d-eval ALGO=uniad_tiny CONTROLLER=lqr      # 同じプランナ + LQR
make b2d-eval ALGO=hydranext
make b2d-matrix ALGOS="uniad_tiny vad hydranext" CONTROLLERS="pid lqr"   # 全組合せ → compare.md
make b2d-eval ALGO=vad ROUTES=220                 # 公式 Bench2Drive-220（1 GPU で数日）
```

結果は `${HOST_DATA_ROOT}/b2d_eval/<algo>_<controller>_<routes>/` に出る。

- `summary.json`: DS、SR、ステータス、違反数、efficiency/smoothness（220 ルートのときは multi-ability も）
- `merged.json`: 公式形式（Bench2Drive の `tools/*.py` にそのまま渡せる）
- `save/*/metric_info.json`: 20Hz の自車状態（smoothness の計算用）

`b2d-compare` は全 run を Markdown 表にまとめる。dev10 の DS/SR はルート数 10 で正規化している
（公式の `merge_route_json.py` は常に 220 で割るため、部分集合では使えない）。

| ALGO | ツリー | config | 重み |
|---|---|---|---|
| uniad_tiny | b2dzoo | `adzoo/uniad/configs/stage2_e2e/tiny_e2e_b2d.py` | `uniad_tiny_b2d.pth` |
| uniad_base | b2dzoo | `adzoo/uniad/configs/stage2_e2e/base_e2e_b2d.py` | `uniad_base_b2d.pth` |
| vad | b2dzoo | `adzoo/vad/configs/VAD/VAD_base_e2e_b2d.py` | `vad_b2d_base.pth` |
| hydranext | hydranext | `adzoo/vad/configs/hydra_next/hydra_next_eval.py` | `hydra_next.pth` + `infos/train_4096_t2d_latestv2.pkl` |

（Bench2DriveZoo の README の表は、UniAD-Tiny と UniAD-Base の config リンクが入れ替わっている。上の対応は
公式評価スクリプト `run_evaluation_multi_uniad*.sh` に合わせた。）

## ステップ 2: ハイブリッド制御（E2E プランナ + LQR/MPC）

3 つの agent は、どれも `self.pidcontroller.control_pid(waypoints, speed, target)` で計画軌道を
制御量に変換している。`closedloop/team_code/trajectory_tracker.py` はこれと同じインターフェースの
`TrajectoryTracker` で、上流 agent を継承した `ad_*_agent.py` が `setup()` の後で差し替える。
上流のコードは変更していない。

| B2D_CONTROLLER | 横方向制御 | 依存 |
|---|---|---|
| `pid`（既定） | 上流の PIDController（ベースライン、上流と同一挙動） | — |
| `lqr` | 運動学自転車モデルの時変 LQR（AD_env の `src/control/lqr_tracker.py`） | numpy/scipy |
| `simple` | pure pursuit + P（`e2e_mpc_bridge` の SimpleMpcController） | — |
| `acados` | 制約付き NMPC（`e2e_mpc_bridge` の AcadosMpcController） | `B2D_WITH_ACADOS=1` でビルド |

- 縦方向は既定で上流 PID のスロットル/ブレーキを使う（停止判断がここに入っているため）。
  `B2D_LONGITUDINAL=model` にすると、トラッカの加速度から目標速度を作る（実験的）。
- 車両モデルは B2D 自車（lincoln.mkz_2020）の較正値。Hydra-NeXt の `forecast_ego_vehicle`
  （carla_garage 由来）にある `wheel_angle = 0.36848336 × steer` と、実効ホイールベース 1.327 m を使う。
- 1 m/s 未満、計画長 1 m 未満、またはソルバ例外のときは PID にフォールバックする（理由は meta に記録）。
- Hydra-NeXt は 4 系統の制御案を平均しており、差し替わるのは軌道系統（4 つのうち 1 つ）だけなので、効果は薄まる。
- `closedloop/` は ro でライブマウントしているので、ゲイン調整は再ビルドなしで再評価できる。
- `make b2d-test` は運動学シミュレーションで、PID / LQR / pure pursuit の追従誤差・符号・ゲインの整合を確認する。

保存は既定で軽量化している。上流の UniAD/VAD は 6 カメラ + BEV の PNG を毎ステップ書くが、本構成では
`meta/*.json`（10 ステップごと）と `metric_info.json` だけを書く。`B2D_SAVE_IMAGES=1` で上流の挙動に戻る。

## ステップ 3: nuScenes 開ループの再現（旧スタック廃止の前に）

Bench2DriveZoo には nuScenes 用の config とデータセットクラスも残っている。この統合 mmcv（torch 2.0.1 +
cu118、Ada 以降の GPU も可）で本家の nuScenes 用重みが同じ数値を出せれば、`docker/uniad2.Dockerfile`
（mmcv 1.6.2 のソースビルド）と `docker/vad.Dockerfile`（cu111 の独立スタック）を廃止できる。

```bash
make b2d-nusc-uniad     # ${HOST_CKPT_DIR}/uniad/uniad_base_e2e.pth, ${HOST_DATA_ROOT}/infos/uniad
make b2d-nusc-vad       # ${HOST_CKPT_DIR}/vad/VAD_base.pth, ${HOST_DATA_ROOT}/infos/vad, --launcher none
# → ${HOST_DATA_ROOT}/work_dirs/b2dzoo_nusc/*.log を make eval-uniad / eval-vad の結果と比較する
```

**未検証**。重みのキー互換と指標の一致を確認するまで、旧 Dockerfile は残しておく。

## 既知の注意点

- RTX 3080 Ti（12 GB）では CARLA（2〜4 GB）と同じ GPU を共有する。まず UniAD-Tiny と dev10 で確認する。
- Bench2Drive 側で既知のこと（上流 README）: UniAD/VAD の評価用 agent は BACK カメラの外部パラメータが
  誤っているが、報告値との一貫性のため修正されていない。本構成もそのまま使っている。
- Hydra-NeXt の agent は、`metric_info.json` を毎ステップ丸ごと書き直す（長いルートでは I/O が増える）。
  また `SAVE_PATH` が必須（`run_closedloop.sh` は常に設定する）。
- CARLA はよくクラッシュする。`run_closedloop.sh` は `RESUME=True` で最大 `MAX_RESTARTS` 回再起動し、
  記録済みのルートは飛ばす。
