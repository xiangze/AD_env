# ============================================================================
# make/cosim-sparsedrive.mk — SparseDrive / SparseDriveV2 × acados・LQR の協調シミュレーション
#   Makefile から include(make/acados.mk・make/sparsedrivev2.mk の後)。
#   UniAD/VAD(make/acados.mk)と同じく「計画の書き出し → 追従器」の流れで、
#   受け渡しは /mnt/data/cosim/{plans,control}。
#
# SparseDrive(nuScenes 開ループ)
#   make export-plan-sparsedrive   tools/test.py --out → extract_plan.py → plans/sparsedrive_plan.npz
#   make cosim-sparsedrive         acados NMPC(make cosim-sparsedrive-lqr で LQR)
#
# SparseDriveV2(NAVSIM v1。事前に make sv2-cache-test sv2-metric-v1)
#   make export-plan-sv2           navsim_cosim.py export → plans/sv2_plan.npz(8 点 × 0.5 s)
#   make cosim-sv2                 run_cosim.py(acados, --Tf 4.0)。LQR は cosim-sv2-lqr
#   make rollout-sv2 CTRL=lqr      計画を追従器で 4 秒走らせた軌跡 → control/sv2_tracked_lqr.npz
#   make score-sv2-tracked CTRL=lqr  計画と追従後軌跡を PDM スコアにかけ、差分を要約
#   make cosim-sv2-all CTRL=lqr    export → rollout → score を通しで
#
# make cosim-summary               control/ にある全トレース・ロールアウトの要約表
# ============================================================================

# ---- SparseDrive ---------------------------------------------------------
SPARSE_CONFIG ?= projects/configs/sparsedrive_small_stage2.py
SPARSE_CKPT   ?= ckpts/sparsedrive_stage2.pth

##@ 追従制御（SparseDrive / SparseDriveV2）
export-plan-sparsedrive: prep-sparsedrive ## SparseDrive の計画を書き出す（GPU）
	mkdir -p $(PLANS) $(CONTROL)
	$(PLAN_COMPOSE) --env-file $(ENV_FILE) up -d sparsedrive
	$(PLAN_COMPOSE) --env-file $(ENV_FILE) exec sparsedrive bash -c \
	  "cd /workspace/SparseDrive && mkdir -p work_dirs && rm -f work_dirs/sparsedrive_results.pkl && \
	   CUDA_VISIBLE_DEVICES=0 python tools/test.py $(SPARSE_CONFIG) $(SPARSE_CKPT) \
	     --eval bbox --out work_dirs/sparsedrive_results.pkl && \
	   $(call RESULT_CHECK,work_dirs/sparsedrive_results.pkl) && \
	   python tools_cosim/extract_plan.py --in work_dirs/sparsedrive_results.pkl --out work_dirs/sparsedrive_plan.npz"
	$(PLAN_COMPOSE) --env-file $(ENV_FILE) cp sparsedrive:/workspace/SparseDrive/work_dirs/sparsedrive_plan.npz $(PLANS)/sparsedrive_plan.npz
	@echo "✓ $(PLANS)/sparsedrive_plan.npz"

cosim-sparsedrive: acados-gen ## SparseDrive の計画を acados で replay
	$(AC_COMPOSE) --env-file $(ENV_FILE) exec acados \
	  python run_cosim.py --controller acados \
	    --plan /data/plans/sparsedrive_plan.npz \
	    --out /out/sparsedrive_control_trace.csv --N $(N) --Tf $(TF) --wheelbase $(WB)

cosim-sparsedrive-lqr: up-acados ## SparseDrive の計画を LQR で replay
	$(AC_COMPOSE) --env-file $(ENV_FILE) exec acados \
	  python run_cosim.py --controller lqr \
	    --plan /data/plans/sparsedrive_plan.npz \
	    --out /out/sparsedrive_control_trace_lqr.csv --N $(N) --Tf $(TF) --wheelbase $(WB)

cosim-sparsedrive-all: export-plan-sparsedrive acados-gen cosim-sparsedrive cosim-summary ## export → acados replay
cosim-sparsedrive-lqr-all: export-plan-sparsedrive up-acados cosim-sparsedrive-lqr cosim-summary ## export → LQR replay

# ---- SparseDriveV2 (NAVSIM v1) --------------------------------------------
# 公式 scripts/evaluation/run_pdm_score_navtest_v1.sh と同じ上書き
SV2_CKPT_V1     ?= ckpt/sparsedrive_navsimv1.ckpt
SV2_METRIC_V1   ?= exp/metric_cache_navtestv1
SV2_DATA_CACHE  ?= exp/data_cache_navtest
SV2_BATCH       ?= 8
SV2_LIMIT       ?= 0
SV2_TF          ?= 4.0
# nuPlan / NAVSIM の自車(Chrysler Pacifica)のホイールベース
SV2_WB          ?= 3.089
CTRL            ?= lqr
SV2_HYDRA_ARGS = train_test_split=navtest agent=sparsedrive_agent agent.checkpoint_path=$(SV2_CKPT_V1) \
  metric_cache_path=$(SV2_METRIC_V1) +test_cache_path=$(SV2_DATA_CACHE) \
  dataloader.params.batch_size=$(SV2_BATCH) +agent.config.dataset_version=v1 \
  '+agent.config.metrics=[no_at_fault_collisions,drivable_area_compliance,driving_direction_compliance,time_to_collision_within_bound,comfort,ego_progress]' \
  '+agent.config.velocity_filter_num=[64,20]'

export-plan-sv2: ## SparseDriveV2（NAVSIM）の計画を書き出す（GPU）
	mkdir -p $(PLANS) $(CONTROL)
	$(SV2_COMPOSE) up -d sparsedrivev2
	$(SV2_EXEC) "mkdir -p exp/cosim && HYDRA_FULL_ERROR=1 python /workspace/tools_cosim/navsim_cosim.py \
	  $(SV2_HYDRA_ARGS) experiment_name=cosim_sv2_export \
	  +cosim_mode=export +cosim_out=exp/cosim/sv2_plan.npz +cosim_limit=$(SV2_LIMIT)"
	$(SV2_COMPOSE) cp sparsedrivev2:/workspace/SparseDriveV2/exp/cosim/sv2_plan.npz $(PLANS)/sv2_plan.npz
	@echo "✓ $(PLANS)/sv2_plan.npz"

# 1 フレーム目の制御入力だけを記録する replay(UniAD/VAD の cosim-* と同じ形式)
cosim-sv2: ## SparseDriveV2 の計画を acados で replay
	$(MAKE) --no-print-directory acados-gen TF=$(SV2_TF)
	$(AC_COMPOSE) --env-file $(ENV_FILE) exec acados \
	  python run_cosim.py --controller acados --plan /data/plans/sv2_plan.npz \
	    --out /out/sv2_control_trace.csv --N $(N) --Tf $(SV2_TF) --wheelbase $(SV2_WB)

cosim-sv2-lqr: up-acados ## SparseDriveV2 の計画を LQR で replay
	$(AC_COMPOSE) --env-file $(ENV_FILE) exec acados \
	  python run_cosim.py --controller lqr --plan /data/plans/sv2_plan.npz \
	    --out /out/sv2_control_trace_lqr.csv --N $(N) --Tf $(SV2_TF) --wheelbase $(SV2_WB)

# 計画の 4 秒を追従器で実際に走らせる(制御周期 0.1 s、予測 2 s)
rollout-sv2: up-acados ## 計画を追従器で走らせる（CTRL=lqr|acados）
	$(AC_COMPOSE) --env-file $(ENV_FILE) exec acados \
	  python /workspace/tools_cosim/rollout_tracking.py --controller $(CTRL) \
	    --plan /data/plans/sv2_plan.npz --out /out/sv2_tracked_$(CTRL).npz --csv /out/sv2_tracked_$(CTRL).csv \
	    --wheelbase $(SV2_WB) --limit $(SV2_LIMIT)

# 計画と追従後の軌跡を同じトークンで PDM スコアにかけ、差分を control/sv2_score_$(CTRL).json に
score-sv2-tracked: ## 計画と追従後の軌跡を PDM スコアで比べる
	$(SV2_COMPOSE) up -d sparsedrivev2
	$(SV2_EXEC) "mkdir -p exp/cosim"
	$(SV2_COMPOSE) cp $(PLANS)/sv2_plan.npz sparsedrivev2:/workspace/SparseDriveV2/exp/cosim/sv2_plan.npz
	$(SV2_COMPOSE) cp $(CONTROL)/sv2_tracked_$(CTRL).npz sparsedrivev2:/workspace/SparseDriveV2/exp/cosim/sv2_tracked_$(CTRL).npz
	$(SV2_EXEC) "HYDRA_FULL_ERROR=1 python /workspace/tools_cosim/navsim_cosim.py \
	  $(SV2_HYDRA_ARGS) experiment_name=cosim_sv2_score_$(CTRL) \
	  +cosim_mode=score +cosim_plan=exp/cosim/sv2_plan.npz +cosim_tracked=exp/cosim/sv2_tracked_$(CTRL).npz \
	  +cosim_out=exp/cosim/sv2_score_$(CTRL).json"
	$(SV2_COMPOSE) cp sparsedrivev2:/workspace/SparseDriveV2/exp/cosim/sv2_score_$(CTRL).json $(CONTROL)/sv2_score_$(CTRL).json
	@echo "✓ $(CONTROL)/sv2_score_$(CTRL).json"

cosim-sv2-all: export-plan-sv2 rollout-sv2 score-sv2-tracked ## export-plan-sv2 → rollout-sv2 → score-sv2-tracked

# ---- まとめ ---------------------------------------------------------------
cosim-summary: up-acados ## control/ の結果を 1 つの表にまとめる（summarize_cosim.py）
	$(AC_COMPOSE) --env-file $(ENV_FILE) exec acados python /workspace/tools_cosim/summarize_cosim.py /out

.PHONY: export-plan-sparsedrive cosim-sparsedrive cosim-sparsedrive-lqr cosim-sparsedrive-all \
        cosim-sparsedrive-lqr-all export-plan-sv2 cosim-sv2 cosim-sv2-lqr rollout-sv2 score-sv2-tracked \
        cosim-sv2-all cosim-summary
