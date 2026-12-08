# ============================================================
# Makefile — UniAD + WorldEngine Docker ビルド・運用
#
# ビルド順序:
#   ① base       → 共有レイヤ (APT / Python / PyTorch)
#   ② uniad2     → base を継承 (mmcv wheel + UniAD)
#   ③ algengine  → base を継承 (mmcv src build + WorldEngine)
#   ④ simengine  → base を継承 (gsplat + Ray + SimEngine)
#
# ② ③ ④ は base さえできれば並列ビルド可能
# ============================================================
.PHONY: help collect-metrics build-base build-uniad2 build-algengine build-simengine \
        build-all build-parallel \
        up-uniad2 up-algengine up-simengine up-all \
        train-stage1 train-stage2 train-rl \
        eval-openloop eval-closedloop eval-worldengine-closedloop \
        eval-uniad-openloop eval-vad-base \
        rollout extract-rare tensorboard \
        down clean

include make/help.mk
HELP_FILTER ?=

# compose ファイルは compose/ にあるので --project-directory . が要る(相対パスをリポジトリのルート基準にする)
COMPOSE   = docker compose --project-directory . -f compose/docker-compose.yml
ENV_FILE  = .env
BASE_TAG  = uniad-worldengine-base:latest
DATA_ROOT ?= /mnt/data

# preare nuscenes mini dataset for eval-uniad-openloop-mini
##@ nuScenes mini（最短の動作確認）
prepare-mini: ## nuScenes mini の展開・motion anchor・info pkl を用意（既存の info は上書きしない）
	DATA_ROOT=$(DATA_ROOT) ENV_FILE=$(ENV_FILE) COMPOSE="$(COMPOSE)" scripts/prepare_mini_data.sh

# ダウンロードだけ手動 → あとは prepare-mini → eval-uniad-openloop の2手
eval-mini: prepare-mini up-uniad2 eval-uniad-openloop ## prepare-mini → UniAD 起動 → 開ループ評価

##@ チェック
check: ## 速いチェック（runs/ 契約・video_eval のテストと compileall。Makefile.runs の check）
	$(MAKE) --no-print-directory -f Makefile.runs check

##@ 指標の集約
METRICS_SOURCES ?= docs/metrics_sources.json
collect-metrics: ## 全系統の指標を 1 つの表に（docs/metrics_sources.json → docs/metrics_table.{csv,json}。定義は docs/metrics.md）
	python3 src/tools_eval/collect_metrics.py $(METRICS_SOURCES) --csv docs/metrics_table.csv --json docs/metrics_table.json

##@ ヘルプ
help: ## このヘルプ（HELP_FILTER=<正規表現> でターゲット名を絞り込み）
	@echo "=== AD_env（make <ターゲット>） ==="
	@$(call help_cmd,$(HELP_FILTER))

# ────────────────────────────────────────────────────────────
# ビルド — 順序が重要
# ────────────────────────────────────────────────────────────

# ① ベースイメージ (他の全イメージが依存するため必ず最初に実行)
##@ ビルド（WorldEngine / UniAD）
build-base: ## ① ベースイメージ（必ず最初に）
	docker build \
	    -f docker/base.Dockerfile \
	    -t $(BASE_TAG) \
	    .
	@echo "✓ base image built: $(BASE_TAG)"

#build-worldengine-base:
#	docker build -f docker/base.Dockerfile -t uniad-worldengine-base:latest .

# ② UniAD 事前学習 (build-base が完了してから実行)
build-uniad2: build-base ## ② UniAD イメージ（build-base の後）
	docker build \
	    -f docker/uniad2.Dockerfile \
	    -t uniad2:latest \
	    .

# ③ AlgEngine RL (build-base が完了してから実行)
build-algengine: build-base ## ③ AlgEngine RL イメージ（build-base の後）
	docker build \
	    -f docker/algengine.Dockerfile \
	    -t algengine:latest \
	    .

# ④ SimEngine 3DGS (build-base が完了してから実行)
build-simengine: build-base ## ④ SimEngine 3DGS イメージ（build-base の後）
	docker build \
	    -f docker/simengine.Dockerfile \
	    -t simengine:latest \
	    .

# 全イメージを順番にビルド (安全な直列実行)
build-all: build-base build-uniad2 build-algengine build-simengine ## ①〜④ を順番にビルド
	@echo "✓ All images built."

# ② ③ ④ を並列ビルド (base 完了後に make -j3 で実行)
# 使い方: make build-base && make build-parallel -j3
build-parallel: build-uniad2 build-algengine build-simengine ## ②③④ を並列ビルド（make build-base && make build-parallel -j3）

# ────────────────────────────────────────────────────────────
# 起動
# ────────────────────────────────────────────────────────────
##@ 起動
up-uniad2: ## UniAD コンテナ起動
	$(COMPOSE) --env-file $(ENV_FILE) up -d uniad2

up-algengine: ## AlgEngine コンテナ起動
	$(COMPOSE) --env-file $(ENV_FILE) up -d algengine

up-simengine: ## SimEngine HEAD + WORKER 起動
	$(COMPOSE) --env-file $(ENV_FILE) up -d simengine-head simengine-worker

up-all: ## compose/docker-compose.yml の全サービスを起動
	$(COMPOSE) --env-file $(ENV_FILE) up -d

tensorboard: ## TensorBoard（port 6006）
	$(COMPOSE) --env-file $(ENV_FILE) up -d tensorboard
	@echo "TensorBoard: http://localhost:6006"

scale-workers: ## SimEngine WORKER を N 台に増減（N=<台数>）
	$(COMPOSE) --env-file $(ENV_FILE) \
	    up -d --scale simengine-worker=$(N) simengine-worker

# ────────────────────────────────────────────────────────────
# 学習・評価
# ────────────────────────────────────────────────────────────
##@ 学習・WorldEngine
train-stage1: ## UniAD Stage1（Perception）学習
	$(COMPOSE) --env-file $(ENV_FILE) exec uniad2 \
	    bash -c "cd /workspace/UniAD && \
	    ./tools/dist_train.sh \
	        projects/configs/stage1_track_map/base_track_map.py 8 \
	        --work-dir work_dirs/stage1_base"

train-stage2: ## UniAD Stage2（E2E）学習
	$(COMPOSE) --env-file $(ENV_FILE) exec uniad2 \
	    bash -c "cd /workspace/UniAD && \
	    ./tools/dist_train.sh \
	        projects/configs/stage2_e2e/base_e2e.py 8 \
	        --work-dir work_dirs/stage2_e2e"

train-rl: ## AlgEngine RL ファインチューニング
	$(COMPOSE) --env-file $(ENV_FILE) exec algengine \
	    bash -c "./scripts/e2e_dist_train.sh \
	        configs/worldengine/e2e_uniad_50pct_rlft_rare_log.py 8 \
	        work_dirs/e2e_uniad_50pct/epoch_20.pth"

rollout: ## SimEngine ロールアウト生成
	$(COMPOSE) --env-file $(ENV_FILE) exec simengine-head \
	    bash scripts/run_ray_distributed_rollout.sh \
	        /workspace/WorldEngine/projects/AlgEngine/configs/worldengine/e2e_uniad_50pct.py \
	        /workspace/WorldEngine/data/alg_engine/ckpts/e2e_uniad_50pct_ep20.pth \
	        e2e_uniad_50pct \
	        navtrain_50pct_collision \
	        navtrain

extract-rare: ## PDMS から希少ケースを抽出
	$(COMPOSE) --env-file $(ENV_FILE) exec algengine \
	    python scripts/rare_case_sampling_by_pdms.py \
	        --pdm-result work_dirs/e2e_uniad_50pct/navtest.csv \
	        --base-split configs/navsim_splits/navtest_split/navtest.yaml \
	        --output-dir configs/navsim_splits/navtest_split/e2e_uniad_50pct_rare

# ────────────────────────────────────────────────────────────
# open loop精度評価
# ────────────────────────────────────────────────────────────
UNIAD_EVAL_CFG  ?= projects/configs/stage2_e2e/base_e2e.py
UNIAD_EVAL_CKPT ?= ckpts/uniad_base_e2e.pth
UNIAD_EVAL_GPUS ?= 1

##@ 評価（UniAD / WorldEngine）
eval-uniad-openloop: ## UniAD 開ループ評価（uniad2 起動済みで）
	$(COMPOSE) --env-file $(ENV_FILE) exec uniad2 \
	  bash -c "cd /workspace/UniAD && \
	    ./tools/uniad_dist_eval.sh $(UNIAD_EVAL_CFG) $(UNIAD_EVAL_CKPT) $(UNIAD_EVAL_GPUS) " 

eval-uniad-openloop-mini: ## UniAD 開ループ評価（mini の info をコンテナ内で作ってから）
	$(COMPOSE) --env-file $(ENV_FILE) exec uniad2 bash -c \
		"cd /workspace/UniAD && \
		python tools/create_data.py nuscenes \
			--root-path ./data/nuscenes \
			--out-dir ./data/infos \
			--extra-tag nuscenes \
			--version v1.0-mini \
			--canbus ./data/nuscenes"

	$(COMPOSE) --env-file $(ENV_FILE) exec uniad2 \
		bash -c "cd /workspace/UniAD && CUDA_VISIBLE_DEVICES=0 \
		python tools/test.py projects/configs/stage2_e2e/base_e2e.py \
		ckpts/uniad_base_e2e.pth --launcher none --eval bbox \
		--cfg-options data.test.ann_file=data/infos/nuscenes_infos_temporal_val.pkl"

# 	./tools/uniad_dist_eval.sh projects/configs/stage2_e2e/base_e2e.py \
# 		ckpts/uniad_base_e2e.pth 1 \
# 		--cfg-options \
# 		data.test.ann_file=data/infos/nuscenes_infos_temporal_val.pkl \
# 		data.test.data_root=data/nuscenes/"

eval-openloop: ## WorldEngine（AlgEngine）の開ループ評価
	$(COMPOSE) --env-file $(ENV_FILE) exec algengine \
	    bash -c "./scripts/e2e_dist_eval.sh \
	        configs/worldengine/e2e_uniad_50pct_rlft_rare_log.py \
	        work_dirs/e2e_uniad_50pct_rlft_rare_log/epoch_8.pth 1"

eval-worldengine-closedloop: ## WorldEngine（SimEngine）の閉ループ評価
	$(COMPOSE) --env-file $(ENV_FILE) exec simengine-head \
	    bash /workspace/WorldEngine/projects/AlgEngine/scripts/run_ray_distributed_testing.sh \
	        /workspace/WorldEngine/projects/AlgEngine/configs/worldengine/e2e_uniad_50pct_rlft_rare_log.py \
	        /workspace/WorldEngine/projects/AlgEngine/work_dirs/e2e_uniad_50pct_rlft_rare_log/epoch_8.pth \
	        e2e_uniad_rlft navtest_failures NR

# ────────────────────────────────────────────────────────────
# クリーンアップ
# ────────────────────────────────────────────────────────────
##@ 停止・削除
down: ## 全コンテナ停止
	$(COMPOSE) --env-file $(ENV_FILE) down

clean: ## コンテナ・ローカルイメージ・ボリュームを削除
	$(COMPOSE) --env-file $(ENV_FILE) down --rmi local --volumes --remove-orphans
	docker rmi $(BASE_TAG) 2>/dev/null || true

# ────────────────────────────────────────────────────────────
# mmcv CUDA op 後ビルド (初回コンテナ起動後に一度だけ実行)
# ────────────────────────────────────────────────────────────
##@ mmcv CUDA op
build-mmcv-ops-uniad2: ## mmcv の CUDA op をビルド（uniad2 コンテナ）
	$(COMPOSE) --env-file $(ENV_FILE) exec uniad2 \
	    scripts/build_mmcv_ops.sh

build-mmcv-ops-algengine: ## mmcv の CUDA op をビルド（algengine コンテナ）
	$(COMPOSE) --env-file $(ENV_FILE) exec algengine \
	    scripts/build_mmcv_ops.sh

build-mmcv-ops-all: build-mmcv-ops-uniad2 build-mmcv-ops-algengine ## 上の 2 つ
	@echo "✓ mmcv CUDA ops built in all containers."

# ────────────────────────────────────────────────────────────
# 軽量化 (Compression)
# ────────────────────────────────────────────────────────────
COMPRESSION_CKPT  ?= ckpts/uniad_base_e2e.pth
COMPRESSION_CFG   ?= projects/configs/stage2_e2e/base_e2e.py
VRAM_BUDGET       ?= 12

# FP16 量子化
##@ 軽量化・ファインチューニング（UniAD）
compress-fp16: ## FP16 量子化
	$(COMPOSE) --env-file $(ENV_FILE) exec uniad2 \
	    python3 tools/compression/quantize.py \
	        --config $(COMPRESSION_CFG) \
	        --ckpt   $(COMPRESSION_CKPT) \
	        --mode   fp16 \
	        --out    ckpts/uniad_fp16.pth

# INT8 動的量子化
compress-int8: ## INT8 動的量子化
	$(COMPOSE) --env-file $(ENV_FILE) exec uniad2 \
	    python3 tools/compression/quantize.py \
	        --config $(COMPRESSION_CFG) \
	        --ckpt   $(COMPRESSION_CKPT) \
	        --mode   int8 \
	        --out    ckpts/uniad_int8.pth

# 軽量 config 生成 (VRAM_BUDGET GB 向け)
make-lite-config: ## VRAM_BUDGET GB 向けの軽量 config を生成
	$(COMPOSE) --env-file $(ENV_FILE) exec uniad2 \
	    python3 tools/compression/make_lite_config.py \
	        --base-config $(COMPRESSION_CFG) \
	        --vram-budget $(VRAM_BUDGET) \
	        --out-dir     projects/configs/stage2_e2e/

# 全 VRAM プロファイルの config を一括生成
make-lite-config-all: ## 全 VRAM プロファイルの軽量 config を生成
	$(COMPOSE) --env-file $(ENV_FILE) exec uniad2 \
	    python3 tools/compression/make_lite_config.py \
	        --base-config $(COMPRESSION_CFG) \
	        --out-dir     projects/configs/stage2_e2e/ \
	        --all

# ────────────────────────────────────────────────────────────
# ファインチューニング (Fine-tuning)
# ────────────────────────────────────────────────────────────
FT_CKPT    ?= ckpts/uniad_base_e2e.pth
FT_CFG     ?= projects/configs/stage2_e2e/base_e2e.py
FT_DATA    ?= data/custom/infos_train.pkl
FT_GPUS    ?= 4
FT_EPOCHS  ?= 8
FT_VRAM    ?= 40
FT_OUT     ?= work_dirs/finetune_$(shell date +%Y%m%d_%H%M%S)

# データ前処理 (nuScenes / ACDC / カスタム CSV)
prepare-data-nuscenes: ## ファインチューニング用データ前処理（nuScenes）
	$(COMPOSE) --env-file $(ENV_FILE) exec uniad2 \
	    python3 tools/finetune/prepare_custom_data.py \
	        --input-format nuscenes \
	        --data-root    data/nuscenes \
	        --out-dir      data/custom \
	        --split        train

prepare-data-acdc: ## ファインチューニング用データ前処理（ACDC）
	$(COMPOSE) --env-file $(ENV_FILE) exec uniad2 \
	    python3 tools/finetune/prepare_custom_data.py \
	        --input-format acdc \
	        --data-root    data/acdc \
	        --conditions   fog rain night \
	        --out-dir      data/custom_acdc \
	        --split        train

# ドメイン適応 FT (Planning Head のみ, 軽量)
finetune-domain: ## ドメイン適応 FT（Planning Head のみ）
	$(COMPOSE) --env-file $(ENV_FILE) exec uniad2 \
	    python3 tools/finetune/finetune.py \
	        --mode    domain \
	        --config  $(FT_CFG) \
	        --ckpt    $(FT_CKPT) \
	        --data    $(FT_DATA) \
	        --gpus    $(FT_GPUS) \
	        --epochs  $(FT_EPOCHS) \
	        --vram    $(FT_VRAM) \
	        --out-dir $(FT_OUT)

# タスク特化 FT (BEV Encoder も更新)
finetune-task: ## タスク特化 FT（BEV Encoder も更新）
	$(COMPOSE) --env-file $(ENV_FILE) exec uniad2 \
	    python3 tools/finetune/finetune.py \
	        --mode    task \
	        --config  $(FT_CFG) \
	        --ckpt    $(FT_CKPT) \
	        --data    $(FT_DATA) \
	        --gpus    $(FT_GPUS) \
	        --epochs  20 \
	        --vram    $(FT_VRAM) \
	        --out-dir $(FT_OUT)

# ────────────────────────────────────────────────────────────
# GCP ジョブ投入 (Python ベース)
# ────────────────────────────────────────────────────────────
##@ GCP（Vertex AI）
gcp-eval: ## Vertex AI で評価ジョブを投入
	python3 tools/gcp/submit_job.py \
	    --job-type eval \
	    --tasks    $(EVAL_TASKS) \
	    --ckpt     $(GCS_CKPT) \
	    --gpus     $(N_GPUS)

gcp-finetune: ## Vertex AI でファインチューニングジョブを投入
	python3 tools/gcp/submit_job.py \
	    --job-type finetune \
	    --ft-mode  $(FT_MODE) \
	    --data     $(GCS_DATA) \
	    --gpus     $(N_GPUS)

gcp-rl: ## Vertex AI で RL ジョブを投入（8 GPU）
	python3 tools/gcp/submit_job.py \
	    --job-type rl \
	    --gpus     8

# ────────────────────────────────────────────────────────────
# VAD (Vectorized Autonomous Driving)
# 注意: UniAD とは独立した Python 3.8 / CUDA 11.1 / torch 1.9 環境
# docker/vad.Dockerfile は docker/base.Dockerfile に依存しない (独自 FROM)
# ────────────────────────────────────────────────────────────
# VAD の config / ckpt はここだけで決める(eval-vad / export-plan-vad も同じ値を使う)。
# 以前は ?= が 4 か所にあり、最初のここ(VAD_base_stage_2.py)だけが効いていた
VAD_CONFIG ?= projects/configs/VAD/VAD_base_stage_2.py
VAD_CKPT   ?= ckpts/VAD_base.pth
VAD_OUT    ?= eval_results/vad_$(shell date +%Y%m%d_%H%M%S)

##@ VAD（base compose）
build-vad: ## VAD イメージ
	docker build -f docker/vad.Dockerfile -t vad:latest .
	@echo "✓ VAD image built: vad:latest"
# VAD コンテナ起動
up-vad: ## VAD コンテナ起動
	$(COMPOSE) --env-file $(ENV_FILE) up -d vad

# nuScenes 用 VAD 専用 info pkl を生成(初回のみ。data/nuscenes へ書き込む)
prepare-vad-data: ## VAD 用 info pkl を生成（data/nuscenes に書く旧方式。標準は prep-vad）
	$(COMPOSE) --env-file $(ENV_FILE) exec vad bash -c "cd /workspace/VAD && \
	  python tools/data_converter/vad_nuscenes_converter.py nuscenes \
	    --root-path ./data/nuscenes --out-dir ./data/nuscenes \
	    --extra-tag vad_nuscenes --version v1.0-trainval --canbus ./data"

# 評価は単一 GPU・非分散(VAD 公式の指定)
# base compose のまま・prep なしで回す版。標準は後段の eval-vad(compose/multimodel.yml + prep-vad)
eval-vad-base: ## VAD 開ループ評価（base compose・prep なし。標準は eval-vad）
	$(COMPOSE) --env-file $(ENV_FILE) exec vad bash -c "cd /workspace/VAD && \
	  CUDA_VISIBLE_DEVICES=0 python tools/test.py $(VAD_CONFIG) $(VAD_CKPT) \
	    --launcher none --eval bbox --tmpdir tmp $(VAD_TEST_OPTS)"

eval-vad-tiny: ## VAD-Tiny の評価
	$(COMPOSE) --env-file $(ENV_FILE) exec vad \
	    python3 /workspace/VAD/eval_scripts/eval_vad.py \
	        --config  projects/configs/VAD/VAD_tiny_stage_2.py \
	        --ckpt    ckpts/VAD_tiny.pth \
	        --out-dir $(VAD_OUT) \
	        --variant tiny

# VAD-Tiny 学習 (8 GPU)
train-vad-tiny: ## VAD-Tiny 学習（8 GPU）
	$(COMPOSE) --env-file $(ENV_FILE) exec vad \
	    python3 -m torch.distributed.run \
	        --nproc_per_node=8 \
	        --master_port=2333 \
	        tools/train.py \
	        projects/configs/VAD/VAD_tiny_stage_2.py \
	        --launcher pytorch \
	        --deterministic \
	        --work-dir work_dirs/vad_tiny

# VAD-Base 学習 (8 GPU)
train-vad-base: ## VAD-Base 学習（8 GPU）
	$(COMPOSE) --env-file $(ENV_FILE) exec vad \
	    python3 -m torch.distributed.run \
	        --nproc_per_node=8 \
	        --master_port=2333 \
	        tools/train.py \
	        projects/configs/VAD/VAD_base_stage_2.py \
	        --launcher pytorch \
	        --deterministic \
	        --work-dir work_dirs/vad_base

# ────────────────────────────────────────────────────────────
# 量子化・蒸留後の精度評価
# ────────────────────────────────────────────────────────────
COMP_CONFIG  ?= projects/configs/stage2_e2e/base_e2e.py
COMP_OUT     ?= eval_results/compression_$(shell date +%Y%m%d_%H%M%S)

# UniAD: FP32 / FP16 / INT8 の精度比較
##@ 量子化・蒸留の評価
eval-compression-uniad: ## UniAD の FP32 / FP16 / INT8 の精度比較
	$(COMPOSE) --env-file $(ENV_FILE) exec uniad2 \
	    python3 eval_scripts/eval_compressed.py \
	        --model   uniad \
	        --config  $(COMP_CONFIG) \
	        --ckpts   ckpts/uniad_base_e2e.pth:fp32 \
	                  ckpts/uniad_fp16.pth:fp16 \
	                  ckpts/uniad_int8.pth:int8 \
	        --tasks   planning,tracking \
	        --out-dir $(COMP_OUT)/uniad

# VAD: FP32 / FP16 の精度比較
eval-compression-vad: ## VAD の FP32 / FP16 の精度比較
	$(COMPOSE) --env-file $(ENV_FILE) exec vad \
	    python3 eval_scripts/eval_compressed.py \
	        --model    vad \
	        --variant  base \
	        --config   projects/configs/VAD/VAD_base_stage_2.py \
	        --ckpts    ckpts/VAD_base.pth:fp32 \
	                   ckpts/VAD_base_fp16.pth:fp16 \
	        --out-dir  $(COMP_OUT)/vad

# UniAD: Teacher(R101) → Student(R50) 蒸留
distill-uniad: ## UniAD 蒸留（R101 → R50）
	$(COMPOSE) --env-file $(ENV_FILE) exec uniad2 \
	    python3 tools/compression/distill.py \
	        --model           uniad \
	        --teacher-config  projects/configs/stage2_e2e/base_e2e.py \
	        --teacher-ckpt    ckpts/uniad_base_e2e.pth \
	        --student-config  projects/configs/stage2_e2e/base_e2e_r50.py \
	        --mode            response \
	        --gpus            8 \
	        --epochs          10 \
	        --out-dir         work_dirs/distill_r101_to_r50

# VAD: Base → Tiny 蒸留
distill-vad: ## VAD 蒸留（Base → Tiny）
	$(COMPOSE) --env-file $(ENV_FILE) exec vad \
	    python3 tools/compression/distill.py \
	        --model           vad \
	        --teacher-config  projects/configs/VAD/VAD_base_stage_2.py \
	        --teacher-ckpt    ckpts/VAD_base.pth \
	        --student-config  projects/configs/VAD/VAD_tiny_stage_2.py \
	        --mode            response \
	        --gpus            4 \
	        --epochs          20 \
	        --out-dir         work_dirs/distill_vad_base_to_tiny

# 全モデルの量子化 + 評価を一括実行
eval-all-compression: ## 全モデルの量子化と評価を一括実行
	$(MAKE) compress-fp16
	$(MAKE) compress-int8
	$(MAKE) eval-compression-uniad
	$(MAKE) eval-compression-vad


# DATA_ROOT は先頭で定義
CL_COMPOSE = $(COMPOSE) -f compose/multimodel.yml
# scripts/prepare_data.sh も eval-* / export-plan-* と同じ compose(compose/multimodel.yml を重ねる)で動かし、
# info を $(DATA_ROOT)/infos/<model>/ に作る。以前は base compose で動かしていたため、
# 作った pkl と評価が読む場所が食い違っていた。
PREP = DATA_ROOT=$(DATA_ROOT) ENV_FILE=$(ENV_FILE) COMPOSE="$(CL_COMPOSE)" scripts/prepare_data.sh
# VAD の config は data/nuscenes 直下の vad_*.pkl を読む。info は data/infos(= $(DATA_ROOT)/infos/vad)
# にあるので読み先を変える。地図アノテーション json もそこに書く(data/nuscenes は書き込まない)。
VAD_TEST_OPTS ?= --cfg-options data.test.ann_file=data/infos/vad_nuscenes_infos_temporal_val.pkl \
                 data.test.map_ann_file=data/infos/nuscenes_map_anns_val.json

# ---- データ準備(生データは1回、info はモデル別) ------------------------
##@ データ準備（モデル別 info）
prep-raw: ## nuScenes 生データの展開（1 回だけ）
	$(PREP) raw
prep-uniad: ## UniAD 用 info（既存は上書きしない）
	$(PREP) uniad
prep-vad: ## VAD 用 info（既存は上書きしない）
	$(PREP) vad
prep-sparsedrive: ## SparseDrive 用 info と anchor
	$(PREP) sparsedrive
prep-all: ## 上の全部
	$(PREP) all

# ---- UniAD open-loop(nuScenes / 1 GPU) ---------------------------------
##@ 開ループ評価（標準。compose/multimodel.yml）
eval-uniad: prep-uniad ## UniAD 開ループ評価（1 GPU）
	$(CL_COMPOSE) --env-file $(ENV_FILE) up -d uniad2
	$(CL_COMPOSE) --env-file $(ENV_FILE) exec uniad2 bash -c \
	  "cd /workspace/UniAD && ./tools/uniad_dist_eval.sh \
	   projects/configs/stage2_e2e/base_e2e.py ckpts/uniad_base_e2e.pth 1"

# ---- VAD open-loop(必ず 1 GPU・非分散。VAD_CONFIG / VAD_CKPT は「VAD」の節で定義) ----
# mini (val 2 シーン) では上流 evaluate が 0 除算で落ちるので、
# VAD_TEST_SCRIPT=tools_cosim/vad_test_safe.py を指定する(該当指標を NaN にするだけの wrapper)
VAD_TEST_SCRIPT ?= tools/test.py
eval-vad: prep-vad ## VAD 開ループ評価（mini では VAD_TEST_SCRIPT=tools_cosim/vad_test_safe.py）
	$(CL_COMPOSE) --env-file $(ENV_FILE) up -d vad
	$(CL_COMPOSE) --env-file $(ENV_FILE) exec vad bash -c \
	  "cd /workspace/VAD && CUDA_VISIBLE_DEVICES=0 \
	   python $(VAD_TEST_SCRIPT) $(VAD_CONFIG) $(VAD_CKPT) --launcher none --eval bbox --tmpdir tmp $(VAD_TEST_OPTS)"

# ---- SparseDrive open-loop ---------------------------------------------
SPARSE_CONFIG ?= projects/configs/sparsedrive_small_stage2.py
SPARSE_CKPT   ?= ckpts/sparsedrive_stage2.pth
eval-sparsedrive: prep-sparsedrive ## SparseDrive 開ループ評価
	$(CL_COMPOSE) --env-file $(ENV_FILE) up -d sparsedrive
	$(CL_COMPOSE) --env-file $(ENV_FILE) exec sparsedrive bash -c \
	  "cd /workspace/SparseDrive && CUDA_VISIBLE_DEVICES=0 \
	   python tools/test.py $(SPARSE_CONFIG) $(SPARSE_CKPT) --eval bbox"

# ---- 3モデルまとめて open-loop -----------------------------------------
eval-all-openloop: eval-uniad eval-vad eval-sparsedrive ## UniAD / VAD / SparseDrive をまとめて
	@echo "✓ UniAD / VAD / SparseDrive open-loop 評価完了"

# 閉ループ評価は系統ごとに名前を分けた(以前は eval-closedloop が 2 回定義され、後勝ちで旧構成が動いていた)
# 旧 Hydra-NeXt 構成(eval-closedloop-legacy / Dockerfile.closedloop)は B6 で削除。Hydra-NeXt は make b2d-eval ALGO=hydranext
eval-closedloop: ## 閉ループ評価の入口（系統の選び方を表示）
	@echo "閉ループ評価は系統を指定してください:"
	@echo "  make b2d-eval ALGO=uniad_tiny|uniad_base|vad|hydranext [CONTROLLER=pid|lqr] [ROUTES=dev10|220]  (CARLA / Bench2Drive)"
	@echo "  make eval-worldengine-closedloop                                                         (WorldEngine / SimEngine)"
	@exit 2

# ---- SparseDriveV2 (NAVSIM トラック) --------------------------------------
-include make/sparsedrivev2.mk
include make/acados.mk
include make/acados-lqr.mk

#### E2E controller cosim
# SparseDrive / SparseDriveV2 の協調シミュレーション(make/acados.mk・make/sparsedrivev2.mk の変数を使う)
include make/cosim-sparsedrive.mk

COSIM_VENV ?= .venv_cosim
COSIM_PY    = $(COSIM_VENV)/bin/python
COSIM_REQ  ?= requirements/requirements-cosim.txt
# N / TF / WB(追従器のホライズンとホイールベース)は make/acados.mk で定義
 
# venv を作って依存を pin(stamp ファイルで再実行をスキップ=冪等)
$(COSIM_VENV)/.installed: $(COSIM_REQ)
	python3 -m venv $(COSIM_VENV)
	$(COSIM_PY) -m pip install --upgrade pip
	$(COSIM_PY) -m pip install -r $(COSIM_REQ)
	$(COSIM_PY) -c "import numpy,scipy; print('numpy',numpy.__version__,'scipy',scipy.__version__)"
	touch $@
 
##@ 追従制御（ホストの venv）
cosim-venv: $(COSIM_VENV)/.installed ## 追従制御用の venv（.venv_cosim）を作る
	@echo "✓ cosim venv ready: $(COSIM_VENV)"
 
# 制御器単体スモーク(npz 不要)
cosim-smoke: cosim-venv ## LQR 追従器の単体スモーク（plan 不要）
	$(COSIM_PY) src/control/lqr_tracker.py
 
# LQR replay(PLAN/OUT を渡す)
PLAN ?= /mnt/data/cosim/plans/uniad_plan.npz
OUT  ?= /tmp/trace_lqr.csv
cosim-lqr: cosim-venv ## PLAN の計画を LQR で replay（OUT に CSV）
	$(COSIM_PY) src/control/run_cosim.py --controller lqr --plan $(PLAN) --out $(OUT) \
	  --N $(N) --Tf $(TF) --wheelbase $(WB)
 
cosim-venv-clean: ## 追従制御用の venv を削除
	rm -rf $(COSIM_VENV)

# cosim-vad-lqr は make/acados-lqr.mk にある(ここにあった「...」だけの定義が上書きしていた)
# ---- Bench2DriveZoo / CARLA 閉ループ (UniAD, VAD, Hydra-NeXt) ---------------
-include make/b2dzoo.mk
include make/lanelet2.mk

# ---- GPU 共有の事前チェック(GPU を使うターゲットに gpu-check-<svc> を挟む。最後に include)
include make/gpucheck.mk
