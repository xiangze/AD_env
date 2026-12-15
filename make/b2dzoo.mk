# ============================================================================
# make/b2dzoo.mk — Bench2DriveZoo base: UniAD / VAD / Hydra-NeXt CARLA closed-loop (b2d-* targets)
#   Included from the end of Makefile. Standalone: make -f make/b2dzoo.mk b2d-help
#
#   Typical flow (single GPU, RTX 3080 Ti):
#     make b2d-build                     # submodules + image (CUDA ops for both trees, ~1 h)
#     make b2d-carla                     # CARLA 0.9.15 + AdditionalMaps -> ${HOST_DATA_ROOT}/carla/0.9.15
#     make b2d-weights b2d-up b2d-verify
#     make b2d-eval ALGO=uniad_tiny                       # dev10 smoke run, upstream PID
#     make b2d-eval ALGO=uniad_tiny CONTROLLER=lqr        # same planner + LQR tracker (step 2)
#     make b2d-matrix ALGOS="uniad_tiny vad hydranext" CONTROLLERS="pid lqr"
#     make b2d-compare
#     make b2d-eval ALGO=vad ROUTES=220                   # official Bench2Drive-220 (takes days)
# ============================================================================
COMPOSE  ?= docker compose --project-directory . -f compose/docker-compose.yml
ENV_FILE ?= .env
include $(dir $(lastword $(MAKEFILE_LIST)))help.mk

B2D_COMPOSE   = $(COMPOSE) -f compose/b2dzoo.yml --env-file $(ENV_FILE)
B2D_DATA_ROOT ?= $(or $(HOST_DATA_ROOT),/mnt/data)
B2D_CKPT_ROOT ?= $(or $(HOST_CKPT_DIR),/mnt/ckpts)

ALGO         ?= uniad_tiny
CONTROLLER   ?= pid
LONGITUDINAL ?= pid
# C4: TRAFFIC=lanelet2 constrains the plan with the Lanelet2 rules (make/lanelet2.mk); TRAFFIC_GEOM=actor|lanelet2
TRAFFIC      ?= off
TRAFFIC_GEOM ?= actor
# TRAFFIC_RESTART=1: lane-following restart plan when the agent stays at rest after a stop sign;
# STOP_NEAR: stop-sign latch radius in m (empty = 3.9 with actor geometry). See lanelet2_traffic.py
TRAFFIC_RESTART ?= 0
# TRAFFIC_APPROACH=1: creep up to an active stop sign when the agent has come to rest too far before it
TRAFFIC_APPROACH ?= 0
STOP_NEAR    ?=
# C3a: TARGET_GATE=1 lets the PID steer on the ticks where it aims at the route target (trajectory_tracker.py)
TARGET_GATE  ?= 0
# C3a tuning: comma-separated diagonals, empty = solver defaults (LQR_Q "10,10,1,1", LQR_R "0.1,0.1", MPC_W "10,10,5,2,0.1,0.5")
LQR_Q ?=
LQR_R ?=
MPC_W ?=
ROUTES       ?= dev10
TAG          ?=
# CARLA_QUALITY=Low: CARLA + model fit on one 12 GB GPU, but scores are only comparable among Low runs
CARLA_QUALITY ?=
# PyTorch allocator: max_split_size_mb cuts fragmentation so uniad_tiny fits next to Epic CARLA on
# 12 GB (peak 11.9 GB incl. the desktop; without it the model was 335 MiB short). Empty = PyTorch default.
B2D_ALLOC_CONF ?= max_split_size_mb:64
# Run the image backbone on 2 cameras at a time (closedloop/team_code/ad_agent_base.py). Same features
# bit for bit (checked on uniad_tiny), backbone peak 1768 -> 1091 MiB. 0 = all 6 at once (upstream).
B2D_BACKBONE_CHUNK ?= 2
ALGOS        ?= uniad_tiny vad hydranext
CONTROLLERS  ?= pid lqr
B2D_SVC       = $(if $(filter hydranext,$(1)),b2d-hydranext,b2d-zoo)
B2D_EXEC      = $(B2D_COMPOSE) exec

.PHONY: b2d-help b2d-submodules b2d-dirs b2d-build b2d-up b2d-down b2d-shell b2d-carla \
        b2d-weights b2d-verify b2d-test b2d-eval b2d-matrix b2d-compare b2d-carla-up \
        b2d-nusc-up b2d-nusc-uniad b2d-nusc-vad

##@ CARLA 閉ループ（Bench2DriveZoo）
b2d-help: ## b2d-* のターゲットだけを表示
	@$(call help_cmd,^b2d-)
	@echo ""
	@echo "  GPU 2 枚: .env に GPU_B2D=0,1 → make b2d-eval ... MODEL_GPU=0 CARLA_GPU=1(コンテナ内の番号)"
	@echo "  全組合せ: make b2d-matrix ALGOS=\"...\" CONTROLLERS=\"...\" のあと make b2d-compare"

b2d-submodules: ## Bench2DriveZoo / Hydra-NeXt / Bench2Drive のサブモジュールを取得
	git submodule update --init Bench2DriveZoo Hydra-NeXt Bench2Drive

# Create the bind-mount sources as the host user (otherwise Docker creates them root-owned and the
# non-root container user cannot write)
b2d-dirs:
	mkdir -p $(B2D_DATA_ROOT)/carla/0.9.15 $(B2D_DATA_ROOT)/b2d_eval \
	         $(B2D_CKPT_ROOT)/b2dzoo $(B2D_CKPT_ROOT)/hydranext/infos

b2d-build: b2d-submodules ## b2dzoo イメージ
	B2D_UID=$$(id -u) B2D_GID=$$(id -g) $(B2D_COMPOSE) build b2d-zoo

b2d-up: b2d-dirs ## b2d-zoo / b2d-hydranext を起動
	$(B2D_COMPOSE) up -d b2d-zoo b2d-hydranext

b2d-down: ## b2d-* を停止
	-$(B2D_COMPOSE) --profile external-carla --profile nuscenes stop b2d-zoo b2d-hydranext b2d-carla b2d-nusc

SVC ?= b2d-zoo
b2d-shell: ## コンテナに入る（SVC=b2d-zoo|b2d-hydranext）
	$(B2D_EXEC) $(SVC) bash

b2d-build-acados: ## b2dzoo に acados を重ねたイメージ（b2dzoo-acados:latest。B2D_CONTROLLER=acados 用。C3）
	docker build -f docker/b2dzoo-acados.Dockerfile -t b2dzoo-acados:latest .

b2d-carla: b2d-dirs ## CARLA 0.9.15 を取得
	$(B2D_COMPOSE) run --rm --no-deps b2d-zoo bash /workspace/tools/install_carla.sh

b2d-weights: b2d-dirs ## 重みを取得
	B2D_CKPT_MODE=rw $(B2D_COMPOSE) run --rm --no-deps b2d-zoo bash /workspace/tools/download_weights.sh b2dzoo
	B2D_CKPT_MODE=rw $(B2D_COMPOSE) run --rm --no-deps b2d-hydranext bash /workspace/tools/download_weights.sh hydranext

VERIFY_MODEL ?= uniad_tiny
b2d-verify: b2d-up ## 環境の確認（verify_env.py、VERIFY_MODEL=<model>）
	$(B2D_EXEC) b2d-zoo python /workspace/tools/verify_env.py --model $(VERIFY_MODEL)
	$(B2D_EXEC) b2d-hydranext python /workspace/tools/verify_env.py --model hydranext

# Tracker unit / kinematic closed-loop tests (no CARLA, no GPU)
b2d-test: b2d-up ## 追従器のテスト（CARLA・GPU 不要）
	$(B2D_EXEC) -e PYTHONPATH=/workspace/ad_closedloop/team_code:/workspace/zoo/b2dzoo/team_code:/workspace/ad_control \
	  b2d-zoo python -m pytest -q -p no:cacheprovider /workspace/ad_closedloop/tests

# ---- closed-loop evaluation ---------------------------------------------------
b2d-carla-up: ## 外部 CARLA サーバを起動（profile external-carla）
	$(B2D_COMPOSE) --profile external-carla up -d b2d-carla

b2d-eval: b2d-up $(if $(filter 1,$(CARLA_EXTERNAL)),b2d-carla-up) ## 閉ループ評価（ALGO=<uniad_tiny|uniad_base|vad|hydranext> CONTROLLER=<pid|lqr|simple|acados> ROUTES=<dev10|220|stopline10|xml> TRAFFIC=<off|lanelet2> CARLA_QUALITY=<Low>）
	$(B2D_EXEC) -e B2D_CONTROLLER=$(CONTROLLER) -e B2D_LONGITUDINAL=$(LONGITUDINAL) \
	  -e B2D_TRAFFIC=$(TRAFFIC) -e B2D_TRAFFIC_GEOM=$(TRAFFIC_GEOM) -e B2D_TRACK_TARGET_GATE=$(TARGET_GATE) -e B2D_TRAFFIC_RESTART=$(TRAFFIC_RESTART) -e B2D_TRAFFIC_APPROACH=$(TRAFFIC_APPROACH) -e B2D_TRAFFIC_STOP_NEAR=$(STOP_NEAR) -e B2D_LQR_Q=$(LQR_Q) -e B2D_LQR_R=$(LQR_R) -e B2D_MPC_W=$(MPC_W) \
	  -e TAG=$(TAG) -e CARLA_EXTERNAL=$(or $(CARLA_EXTERNAL),0) -e CARLA_QUALITY=$(CARLA_QUALITY) -e PYTORCH_CUDA_ALLOC_CONF=$(B2D_ALLOC_CONF) -e B2D_BACKBONE_CHUNK=$(B2D_BACKBONE_CHUNK) \
	  $(if $(MODEL_GPU),-e B2D_MODEL_GPU=$(MODEL_GPU)) $(if $(CARLA_GPU),-e B2D_CARLA_GPU=$(CARLA_GPU)) \
	  $(call B2D_SVC,$(ALGO)) bash /workspace/tools/run_closedloop.sh $(ALGO) $(ROUTES)

b2d-matrix: ## ALGOS × CONTROLLERS を全部評価して b2d-compare
	@for a in $(ALGOS); do for c in $(CONTROLLERS); do \
	  echo "######## $$a / $$c / $(ROUTES)"; \
	  $(MAKE) --no-print-directory b2d-eval ALGO=$$a CONTROLLER=$$c ROUTES=$(ROUTES) || exit 1; \
	done; done
	$(MAKE) --no-print-directory b2d-compare

b2d-compare: b2d-up ## 閉ループ評価の結果を比べる
	$(B2D_EXEC) b2d-zoo python /workspace/tools/compare_closedloop.py /workspace/eval \
	  | tee $(B2D_DATA_ROOT)/b2d_eval/compare.md

# ---- step 3: nuScenes open-loop on the merged mmcv (compare with make eval-uniad / eval-vad) ----
NUSC_UNIAD_CKPT ?= /workspace/ckpts_all/uniad/uniad_base_e2e.pth
NUSC_VAD_CKPT   ?= /workspace/ckpts_all/vad/VAD_base.pth
NUSC_LOG         = work_dirs/$(1)_$$(date +%Y%m%d_%H%M%S).log

b2d-nusc-up: ## nuScenes 開ループ用コンテナを起動（step 3）
	mkdir -p $(B2D_DATA_ROOT)/work_dirs/b2dzoo_nusc
	$(B2D_COMPOSE) --profile nuscenes up -d b2d-nusc

b2d-nusc-uniad: b2d-nusc-up ## 統合 mmcv で UniAD の nuScenes 開ループ評価
	$(B2D_EXEC) b2d-nusc bash -c "./adzoo/uniad/uniad_dist_eval.sh \
	  adzoo/uniad/configs/stage2_e2e/base_e2e.py $(NUSC_UNIAD_CKPT) 1 2>&1 | tee $(call NUSC_LOG,uniad_nusc)"

# VAD: single GPU, non-distributed (--launcher none); info pkl from ${HOST_DATA_ROOT}/infos/vad
b2d-nusc-vad: b2d-nusc-up ## 統合 mmcv で VAD の nuScenes 開ループ評価
	$(B2D_EXEC) b2d-nusc bash -c "CUDA_VISIBLE_DEVICES=0 python adzoo/vad/test.py \
	  adzoo/vad/configs/VAD/VAD_base_e2e.py $(NUSC_VAD_CKPT) --launcher none --eval bbox \
	  --cfg-options data.test.ann_file=data/infos_vad/vad_nuscenes_infos_temporal_val.pkl \
	                data.test.map_ann_file=work_dirs/nuscenes_map_anns_val.json \
	  2>&1 | tee $(call NUSC_LOG,vad_nusc)"
