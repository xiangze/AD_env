# AD_env — 環境・ビルド設計ガイド

UniAD / VAD / SparseDrive(v1, V2)/ Hydra-NeXt を、1台のワークステーション
(単一 GPU 想定, 検証環境: RTX 3080 Ti 12GB / compute capability 8.6)で Docker 運用する
ための設計と、ビルドで踏みやすい落とし穴の対処をまとめる。

各モデルの「導入手順」は `README_docker_jp.md` / `README_docker_en.md`(UniAD 中心)を参照。
本書は**モデルを跨ぐ設計判断と共通のハマりどころ**を扱う。

---

## 1. モデル × データトラック対応表

モデルは依存スタックと評価データで3つのトラックに分かれる。**生データを共有できるのは
同一トラック内だけ**で、info/anchor のフォーマットは全モデル非互換(各自生成)。

| モデル | トラック | 評価 | データ | Python/CUDA/torch | mmcv | 専用 Dockerfile |
| --- | --- | --- | --- | --- | --- | --- |
| UniAD v2.0 | nuScenes | open-loop | nuScenes | 3.9 / 11.8 / 2.0.1 | 1.6.2(src) | docker/uniad2.Dockerfile(+ base) |
| VAD | nuScenes | open-loop | nuScenes | 3.8 / 11.1 / 1.9.1 | 1.4.0(wheel) | docker/vad.Dockerfile |
| SparseDrive v1 | nuScenes | open-loop | nuScenes | 3.8 / 11.6 / 1.13.0 | 1.7.1(wheel) | docker/sparsedrive.Dockerfile |
| SparseDriveV2 | NAVSIM | PDMS/EPDMS | OpenScene + nuplan maps | 3.9(conda) / 11.8 / 2.0.1+cu118 | なし(独自 deformable_aggregation ops) | docker/sparsedrivev2.Dockerfile |
| UniAD / VAD (B2D 版) | CARLA | closed-loop | CARLA 0.9.15(データ不要) | 3.8(conda) / 11.8 / 2.0.1 | Bench2DriveZoo 統合版(in-place build) | docker/b2dzoo.Dockerfile |
| Hydra-NeXt | CARLA | closed-loop | CARLA 0.9.15(データ不要) | 3.8(conda) / 11.8 / 2.0.1 | Hydra-NeXt 同梱(in-place build) | docker/b2dzoo.Dockerfile(旧 Dockerfile.closedloop) |

- **nuScenes トラック**(UniAD/VAD/SparseDrive v1): `/mnt/data/nuscenes` を ro 共用。
- **NAVSIM トラック**(SparseDriveV2): OpenScene(navsim_logs/sensor_blobs)+ nuplan maps。
  nuScenes とは別データ。WorldEngine AlgEngine と同系統。
- **CARLA トラック**(UniAD/VAD の B2D 版, Hydra-NeXt): Bench2Drive 評価器 + CARLA 0.9.15。nuScenes も NAVSIM も使わない。
  詳細は `README_b2dzoo.md`(`make b2d-*`)。

---

## 2. 共有データレイク設計

生データは1コピー、info/anchor と出力だけモデル別に分ける。

```
/mnt/data/
├── downloads/              # 手動DLアーカイブ(nuScenes はログイン必須)
├── nuscenes/               # 共有生データ(UniAD/VAD/SparseDrive v1 が ro 共用)
│   ├── v1.0-mini/ (or v1.0-trainval/)
│   ├── samples/ sweeps/ maps/expansion/ can_bus/
├── openscene/              # NAVSIM トラック(SparseDriveV2)
│   ├── navsim_logs/ sensor_blobs/ maps/
├── infos/{uniad,vad,sparsedrive}/   # モデル別 info pkl(rw)
├── others/                 # UniAD motion anchor
├── navsim_exp/             # NAVSIM キャッシュ・実験出力(rw)
└── work_dirs/{uniad,vad,...}/       # 評価ログ・結果(rw)
/mnt/ckpts/{uniad,vad,sparsedrive,sparsedrivev2,hydranext}/   # 重み(ro)
```

compose は `--project-directory . -f compose/docker-compose.yml -f compose/<model>.yml` の重ね合わせで、各モデルの
マウントを足す。生データは `read_only: true`、生成物・ログは rw(`create_host_path: true`)。

---

## 3. ホスト基盤(全モデル共通)

### 3.1 Docker は apt 版(snap 不可)

snap 版 Docker は confinement が NVIDIA GPU 注入(`nvidia-cuda-mps-control` マウント、
`libnvidia-ml.so.1` 解決)を壊し `--gpus all` が機能しない。**apt 版 Docker CE へ移行**する
(手順は README 参照)。これは全モデルに効く前提条件。

### 3.2 NVIDIA Container Toolkit + 後方互換

`nvidia-ctk runtime configure --runtime=docker` 後、素の CUDA イメージで注入を検証。
ホストドライバが CUDA 13 対応でも、後方互換で 11.x / 11.8 コンテナは動く。
`nvidia-smi` の「CUDA Version」はドライバ上限であり、コンテナ CUDA ではない。

### 3.3 GPU アーキ制約

compute capability 8.6(RTX 30 系)までは本書の各イメージでネイティブ動作。
8.9(Ada)以降は、cu111/cu116 系(VAD / SparseDrive v1)のカーネルを持たないため、
より新しい CUDA ベースへの移植が必要。全 Dockerfile に `TORCH_CUDA_ARCH_LIST="8.6"` を設定。

---

## 4. ビルドの共通ハマりどころ

このプロジェクトで実際に踏んだ順に、原因と恒久対処を記す。**いずれも Dockerfile に
焼き込むのが鉄則**(実行中コンテナでの手当ては再作成で消える)。

### 4.1 `mmcv._ext` が無い

mmcv の CUDA op が未コンパイル。対処はトラックで異なる:

- **wheel が使える場合**(VAD=1.4.0/cu111, SparseDrive v1=1.7.1/cu116, いずれも cp38):
  openmmlab のインデックス指定で wheel を入れれば `_ext` 同梱。Python を 3.8 に保つのが条件。
- **wheel が無い場合**(UniAD: mmcv 1.6.2 × cu118 × **cp39** の wheel が無い):
  ソースビルドになる。`--no-build-isolation` を付け、`FORCE_CUDA=1
  TORCH_CUDA_ARCH_LIST=8.6` で op を焼き込む。検証 import は `cd /tmp` してから
  (ソースツリー `/build/mmcv` 内だと生ソースを読んで `_ext` 不在になる)。

### 4.2 `pkg_resources` 不在でビルド失敗

`--no-build-isolation` 無しのソースビルドで、隔離環境に setuptools が無く
`ModuleNotFoundError: No module named 'pkg_resources'`。→ `--no-build-isolation` を付け、
イメージ側に `setuptools` / `wheel` / `ninja` を用意しておく。

### 4.3 NumPy 2.x による ABI 不整合

torch/mmcv の拡張は NumPy 1.x でビルドされており、実行時 NumPy が 2.x だと
`numpy.core.multiarray failed to import`。`--force-reinstall` が numpy を引き上げるのが
主因。→ 各 Dockerfile 末尾で `numpy==1.23.x` を `--no-deps` 固定。

### 4.4 自前 CUDA op のビルド

mmcv とは別に、各モデルが独自 op を持つ:

- UniAD: mmdet3d 0.17/1.0 系の op(ソースビルド)
- SparseDrive v1: Deformable Aggregation(`projects/mmdet3d_plugin/ops` で setup.py develop)
- いずれも `FORCE_CUDA=1` + `TORCH_CUDA_ARCH_LIST=8.6` で焼き込み。

### 4.5 flash-attn(SparseDrive 系)

ビルドが時間・メモリ食いでこけやすい。`MAX_JOBS=4`(RAM 逼迫時は 2)。版は repo の
`requirement.txt` に合わせる。

### 4.6 ベースイメージ未ビルド

UniAD/algengine は `FROM uniad-worldengine-base`。未ビルドだと Docker Hub を引きに行き
`pull access denied`。→ `make build-base` を先に。

### 4.7 コンテナ即終了

compose の `command: /bin/bash` は `up -d` で TTY 不在のため即 Exit し、後続 `exec` が
`service not running`。→ `command: sleep infinity`(exec で使うサービスは常駐させる)。

---

## 5. データ準備の共通点

### 5.1 nuScenes(手動DL 3点)

ログイン必須のため自動化不可。`/mnt/data/downloads/` に:
`v1.0-mini.tgz`(or trainval)/ `can_bus.zip` / `nuScenes-map-expansion-v1.3.zip`。
展開と info 生成は `scripts/prepare_data.sh <model>`(冪等)。

- info の version は **pkl の `metadata['version']` 由来**。config ではなく pkl が trainval/mini を決める。
- UniAD は map expansion(`maps/expansion/*.json`)と can_bus が必須。
- mini は converter に `--version v1.0-mini` を渡す(UniAD は `tools/create_data.py` が正規ルート)。

### 5.2 容量

trainval は数百 GB。内蔵ディスクが逼迫する場合は外部ストレージを `/mnt/data` にマウント、
または mini で配管確認 → 容量確保後に trainval。mini の指標は論文値と無関係(動作確認用)。

---

## 6. 評価コマンドの型(トラック別)

```bash
# nuScenes open-loop
#   UniAD: 専用ラッパ(dist_test.sh ではない), 1 GPU
./tools/uniad_dist_eval.sh projects/configs/stage2_e2e/base_e2e.py ckpts/uniad_base_e2e.pth 1
#   VAD / SparseDrive v1: mmdet3d test, 必ず 1 GPU 非分散
python tools/test.py <config> <ckpt> --launcher none --eval bbox

# NAVSIM(SparseDriveV2): キャッシュ → メトリックキャッシュ → PDMS/EPDMS 評価
#   ホストからは make sv2-cache-test sv2-metric-v1 sv2-eval-v1 (make/sparsedrivev2.mk)
#   コンテナ内は必ず /workspace/SparseDriveV2 で実行(ckpt/ exp/ を相対参照)
sh scripts/cache/run_dataset_caching_navtest.sh
sh scripts/cache/run_metric_caching_navtest_v1.sh   # v2 は _v2
sh scripts/evaluation/run_pdm_score_navtest_v1.sh   # v2 は _v2

# CARLA(Hydra-NeXt): CARLA サーバ起動後、Bench2Drive leaderboard
TEAM_AGENT=hydra_next_agent.py TEAM_CONFIG=<eval_cfg>+<ckpt> ALGO=hydranext \
  bash leaderboard/scripts/run_evaluation_multi_vad.sh
```

分散評価(複数 GPU)は VAD/SparseDrive で結果が不正確になるため、評価は 1 GPU 非分散。

---

## 7. ファイル一覧

| ファイル | 役割 |
| --- | --- |
| docker/base.Dockerfile | UniAD/algengine 共通ベース(CUDA 11.8 / torch 2.0.1) |
| docker/uniad2.Dockerfile | UniAD v2.0 |
| docker/vad.Dockerfile | VAD(独立スタック cu111) |
| docker/sparsedrive.Dockerfile | SparseDrive v1(cu116, nuScenes) |
| docker/sparsedrivev2.Dockerfile | SparseDriveV2(NAVSIM) |
| docker/b2dzoo.Dockerfile / compose/b2dzoo.yml / make/b2dzoo.mk | CARLA 閉ループ(UniAD / VAD / Hydra-NeXt、Bench2DriveZoo ベース) |
| docker/acados.Dockerfile / compose/acados.yml / make/acados.mk | 追従制御(acados / LQR) |
| compose/multimodel.yml | 共有データレイク + 3 モデル(UniAD / VAD / SparseDrive)の重ね合わせ |
| compose/sparsedrivev2.yml / make/sparsedrivev2.mk | SparseDriveV2 の重ね合わせ / `sv2-*` ターゲット(Makefile から -include) |
| docker/sparsedrivev2.Dockerfile.dockerignore | SparseDriveV2 ビルド専用 context 制限(docker/sparsedrivev2/ のみ送る) |
| docker/sparsedrivev2/ | conda env 定義・entrypoint・重み/データ DL・verify_env.py |
| compose/sparsedrive(v2).yml | SparseDrive 各版のサービス |
| scripts/prepare_data.sh | 生データ展開 + モデル別 info 生成(raw\|uniad\|vad\|sparsedrive\|all) |
| Makefile / make/*.mk | 各モデルのビルド/起動/評価ターゲット(`make help` に一覧) |

---

## 8. バージョン固定の方針

再現性のため、各 Dockerfile の `ARG *_REF` は追跡ブランチ(main/master)ではなく、
**検証済みコミット SHA** に固定することを推奨。torch / mmcv / numpy / flash-attn は
本書の表の値で固定済み。CARLA は 0.9.15 固定。

---

## 8. SparseDriveV2(NAVSIM トラック)固有の注意

- **NAVSIM は SparseDriveV2 同梱版を使う**。SparseDriveV2 リポジトリ自体が navsim devkit(v2.0.0 ベース
  + `navsim/agents/sparsedrive` + `run_pdm_score_navtest_v{1,2}_fast.py`)なので、
  `NAVSIM_DEVKIT_ROOT=/workspace/SparseDriveV2`。上流 autonomousvision/navsim を別 clone・`pip install -e`
  すると `navsim` パッケージが二重になり、公式スクリプトも見つからない。
  WorldEngine(algengine/simengine)が使う NAVSIM v1.1 とは別物なので、コンテナは分けたままにする。
- **CUDA ops**(`navsim/agents/sparsedrive/ops`: deformable_aggregation)は `FORCE_CUDA=1` でビルド時に焼き込み。
  submodule をソースマウントした場合は entrypoint が起動時に再ビルドする。
- **相対パス**: 公式スクリプトは `ckpt/…`(単数形)と `exp/…` を相対参照し、キャッシュは `$NAVSIM_EXP_ROOT` に書く。
  両方を `/workspace/SparseDriveV2/{ckpt,exp}` にマウントし、`NAVSIM_EXP_ROOT` も同じ `exp/` に揃える。
- **ckpt 名**: HF の `sparsedrive_navsimv1_92p2.ckpt` を評価スクリプトが参照する `sparsedrive_navsimv1.ckpt` に
  リネームして保存(`make sv2-weights`)。
- データ・重みは通常 ro マウント。`make sv2-data` / `make sv2-weights` だけ `SV2_DATA_MODE=rw` /
  `SV2_CKPT_MODE=rw` の使い捨てコンテナで書き込む。

---

## 9. CARLA トラック(Bench2DriveZoo ベース)固有の注意

- Bench2DriveZoo と Hydra-NeXt はどちらも `mmcv` / `adzoo` という同名パッケージを持つ。pip install せず、
  `build_ext --inplace` + サービスごとの `ZOO_ROOT`/`PYTHONPATH` で切り替える(`b2d-zoo` / `b2d-hydranext`)。
- 上流 setup.py は `torch.cuda.is_available()` のときしか CUDA 拡張をビルドしない。ビルド時に
  `FORCE_CUDA=1` を見るパッチを当てる(当てないと CPU 版が黙って入る)。
- Bench2Drive の評価器は自分で CarlaUE4.sh を起動する。以前の carla-server + `CARLA_HOST` の構成は使われていなかった(B6 で削除)。
  UE4 は root で起動しないので非 root ユーザで動かし、Vulkan ICD のため `NVIDIA_DRIVER_CAPABILITIES=all` にする。
- 公式の `run_evaluation*.sh` は `CARLA_ROOT=YOUR_CARLA_PATH` と 8 GPU 分割がハードコードされているため、
  `docker/b2dzoo/tools/run_closedloop.sh`(1 GPU、クラッシュ時は RESUME で再起動)を使う。
