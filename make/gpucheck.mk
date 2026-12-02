# ============================================================================
# make/gpucheck.mk — GPU を使うターゲットの前に GPU 共有の事前チェックを挟む
#   Makefile の末尾で include する(B2D_SVC など他の Makefile の定義を使うため最後に置く)。
#
#   make gpu-status                       いまの GPU 使用状況を表示するだけ
#   make gpu-layout                       サービスごとの GPU 割り当て(.env の GPU_*)を表示・検証
#   make gpu-layout-suggest GPUS_N=2          GPU N 枚向けの GPU_* の例を表示(.env に貼る)
#   make eval-vad GPU_CHECK_FORCE=1       問題があっても警告だけで続行
#   make eval-vad GPU_CHECK=0             チェックを外す
#
# 仕組み: 各ターゲットに order-only 前提 `| gpu-check-<サービス>` を足す。
#   gpu-check-<svc> は scripts/gpu_precheck.py --self <svc> を実行し、<svc> に割り当てた GPU について
#   ほかのコンテナが同じ GPU で計算中、<svc> 内に古い GPU プロセスが残っている、
#   空きメモリが GPU_MIN_FREE_MB 未満、のいずれかなら止める。別の GPU を使うコンテナは止めない。
#
# 複数 GPU: .env の GPU_UNIAD2 / GPU_VAD / GPU_SPARSEDRIVE / GPU_SPARSEDRIVEV2 / GPU_B2D /
#   GPU_ALGENGINE / GPU_SIMENGINE にホストの GPU 番号(カンマ区切り可、all 可)を書く。既定はすべて 0。
# ============================================================================
GPU_CHECK       ?= 1
GPU_CHECK_FORCE ?= 0
GPU_MIN_FREE_MB ?= 4000
# CARLA(2〜4 GB)とモデルが同じ GPU に載る閉ループは多めに要求する
# (GPU_B2D に 2 枚割り当てて MODEL_GPU / CARLA_GPU を分けたときは各 GPU の必要量なので 4000 で足りる)
GPU_MIN_FREE_MB_b2d-zoo       ?= 8000
GPU_MIN_FREE_MB_b2d-hydranext ?= 8000
# 複数コンテナで 1 系統になるもの(--self にまとめて渡す)
GPU_SELF_simengine ?= simengine-head,simengine-worker

.PHONY: gpu-status gpu-layout gpu-layout-suggest
##@ GPU 共有
gpu-status: ## GPU を使っているコンテナ・プロセスと空きメモリ（GPU を使うターゲットは自動でチェック。GPU_CHECK=0 で無効）
	@python3 scripts/gpu_precheck.py --report --env-file $(ENV_FILE)

gpu-layout: ## サービスごとの GPU 割り当て（.env の GPU_*）を表示・検証
	@python3 scripts/gpu_layout.py --show --env-file $(ENV_FILE)

GPUS_N ?= 2
gpu-layout-suggest: ## GPU N 枚向けの GPU_* の例（GPUS_N=<枚数>）
	@python3 scripts/gpu_layout.py --suggest $(GPUS_N)

gpu-check-%:
ifeq ($(GPU_CHECK),0)
	@echo "[gpu-check] skipped (GPU_CHECK=0)"
else
	@GPU_CHECK_FORCE=$(GPU_CHECK_FORCE) python3 scripts/gpu_precheck.py --env-file $(ENV_FILE) \
	  --self "$(or $(GPU_SELF_$*),$*)" --min-free-mb $(or $(GPU_MIN_FREE_MB_$*),$(GPU_MIN_FREE_MB))
endif

# ---- nuScenes 開ループ / 学習 ----
eval-uniad eval-uniad-openloop export-plan-uniad train-stage1 train-stage2 \
  eval-compression-uniad distill-uniad: | gpu-check-uniad2
eval-vad eval-vad-base eval-vad-tiny export-plan-vad train-vad-tiny train-vad-base \
  eval-compression-vad distill-vad: | gpu-check-vad
eval-sparsedrive export-plan-sparsedrive: | gpu-check-sparsedrive
# ---- WorldEngine ----
train-rl eval-openloop: | gpu-check-algengine
rollout eval-worldengine-closedloop: | gpu-check-simengine
# ---- NAVSIM ----
sv2-eval-v1 sv2-eval-v2 sv2-eval-navhard sv2-train-v1 sv2-train-v2 export-plan-sv2: | gpu-check-sparsedrivev2
# ---- CARLA 閉ループ / step 3 ----
b2d-eval: | gpu-check-$(call B2D_SVC,$(ALGO))
b2d-nusc-uniad b2d-nusc-vad: | gpu-check-b2d-nusc
