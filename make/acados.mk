# ============================================================================
# make/acados.mk  —  E2E プランナ × acados 追従 NMPC の協調動作
#
# 協調は「プランナ軌道の書き出し → acados が追従制御を解く」という依存チェーン。
# 共有ボリューム /mnt/data/cosim/{plans,control} で受け渡す。
#
# 典型フロー(UniAD の場合):
#   make export-plan-uniad   # E2E 推論(--out pkl)→ extract_plan.py で将来軌道を plans/ に書き出す
#   make acados-gen          # OCP ソルバの C コード生成+コンパイル(初回のみ)
#   make cosim-uniad         # plans/ を読み、acados で [a,delta] を解いて control/ に出力
#   make cosim-report        # 制御トレースの要約(solve率・飽和率など)
# ============================================================================
COMPOSE  ?= docker compose --project-directory . -f compose/docker-compose.yml
ENV_FILE ?= .env
AC_COMPOSE = $(COMPOSE) -f compose/acados.yml
PLANS   = /mnt/data/cosim/plans
CONTROL = /mnt/data/cosim/control
N      ?= 20
TF     ?= 3.0
WB     ?= 2.9

# ---- acados イメージ ----
##@ 追従制御（acados コンテナ）
build-acados: ## acados イメージ
	$(AC_COMPOSE) --env-file $(ENV_FILE) build acados

up-acados: ## acados コンテナ起動
	$(AC_COMPOSE) --env-file $(ENV_FILE) up -d acados

# ---- OCP ソルバの C コード生成+コンパイル(初回のみ。c_generated_code/ が出来る) ----
acados-gen: up-acados ## OCP ソルバの C コード生成とコンパイル（初回・N/TF を変えたとき）
	$(AC_COMPOSE) --env-file $(ENV_FILE) exec acados \
	  python -c "from uniad_vad_acados_mpc import build_solver; build_solver($(N), $(TF)); print('solver generated & compiled')"

# ---- E2E プランナ軌道の書き出し ----------------------------------------
# UniAD/VAD の上流コードは変更しない。tools/test.py の --out で推論結果 pkl を保存し、
# tools_cosim/extract_plan.py で run_cosim.py 用の npz(waypoints / v / token / command)に変換する。
# 出来た npz は docker compose cp でホストの $(PLANS) に取り出す
# (work_dirs が名前付きボリュームでも bind でも同じように動く)。
# compose/multimodel.yml を重ねるのは eval-uniad / eval-vad とデータの置き場所を揃えるため。
PLAN_COMPOSE ?= $(COMPOSE) -f compose/multimodel.yml
UNIAD_PLAN_CFG  ?= projects/configs/stage2_e2e/base_e2e.py
UNIAD_PLAN_CKPT ?= ckpts/uniad_base_e2e.pth
# 単体で使うときの既定値。Makefile から使うときは Makefile の値(同じ)が効く
VAD_CONFIG ?= projects/configs/VAD/VAD_base_stage_2.py
VAD_CKPT   ?= ckpts/VAD_base.pth

# 推論が失敗しても uniad_dist_eval.sh は tee のため終了コード 0 を返すので、結果 pkl の有無で判定する
RESULT_CHECK = test -s $(1) || { echo '[export-plan] 推論結果 $(1) がありません。上の評価ログのエラーを確認してください'; exit 1; }

export-plan-uniad: prep-uniad ## UniAD を --out 付きで推論し plans/uniad_plan.npz を書き出す（GPU）
	mkdir -p $(PLANS) $(CONTROL)
	$(PLAN_COMPOSE) --env-file $(ENV_FILE) up -d uniad2
	$(PLAN_COMPOSE) --env-file $(ENV_FILE) exec uniad2 bash -c \
	  "cd /workspace/UniAD && mkdir -p work_dirs && rm -f work_dirs/uniad_results.pkl && \
	   CUDA_VISIBLE_DEVICES=0 ./tools/uniad_dist_eval.sh $(UNIAD_PLAN_CFG) $(UNIAD_PLAN_CKPT) 1 \
	     --out work_dirs/uniad_results.pkl && \
	   $(call RESULT_CHECK,work_dirs/uniad_results.pkl) && \
	   python tools_cosim/extract_plan.py --in work_dirs/uniad_results.pkl --out work_dirs/uniad_plan.npz"
	$(PLAN_COMPOSE) --env-file $(ENV_FILE) cp uniad2:/workspace/UniAD/work_dirs/uniad_plan.npz $(PLANS)/uniad_plan.npz
	@echo "✓ $(PLANS)/uniad_plan.npz"

# 書き出しに評価は要らないので --eval は付けない(付けると mini では上流 evaluate が 0 除算や
# similaritymeasures 不足で落ち、--out の pkl を書いた後でも && の連鎖が止まる)
export-plan-vad: prep-vad ## VAD を推論し plans/vad_plan.npz を書き出す（GPU）
	mkdir -p $(PLANS) $(CONTROL)
	$(PLAN_COMPOSE) --env-file $(ENV_FILE) up -d vad
	$(PLAN_COMPOSE) --env-file $(ENV_FILE) exec vad bash -c \
	  "cd /workspace/VAD && mkdir -p work_dirs && rm -f work_dirs/vad_results.pkl && \
	   CUDA_VISIBLE_DEVICES=0 python tools/test.py $(VAD_CONFIG) $(VAD_CKPT) \
	     --launcher none --tmpdir tmp --out work_dirs/vad_results.pkl $(VAD_TEST_OPTS) && \
	   $(call RESULT_CHECK,work_dirs/vad_results.pkl) && \
	   python tools_cosim/extract_plan.py --in work_dirs/vad_results.pkl --out work_dirs/vad_plan.npz"
	$(PLAN_COMPOSE) --env-file $(ENV_FILE) cp vad:/workspace/VAD/work_dirs/vad_plan.npz $(PLANS)/vad_plan.npz
	@echo "✓ $(PLANS)/vad_plan.npz"

# ---- 協調実行(plans/ を acados に通して control/ に制御トレース) --------
cosim-uniad: acados-gen ## UniAD の計画を acados で replay
	$(AC_COMPOSE) --env-file $(ENV_FILE) exec acados \
	  python run_cosim.py --controller acados --plan /data/plans/uniad_plan.npz \
	    --out /out/uniad_control_trace.csv --N $(N) --Tf $(TF) --wheelbase $(WB)

cosim-vad: acados-gen ## VAD の計画を acados で replay
	$(AC_COMPOSE) --env-file $(ENV_FILE) exec acados \
	  python run_cosim.py --controller acados --plan /data/plans/vad_plan.npz \
	    --out /out/vad_control_trace.csv --N $(N) --Tf $(TF) --wheelbase $(WB)

# ---- 一気通し(UniAD) --------------------------------------------------
cosim-uniad-all: export-plan-uniad acados-gen cosim-uniad cosim-report ## export-plan-uniad → acados-gen → cosim-uniad → cosim-report
	@echo "✓ UniAD → acados 協調実行 完了"

# ---- 制御トレースの要約 ------------------------------------------------
cosim-report: ## 最新の制御トレースの要約（solve 率・飽和率）
	$(AC_COMPOSE) --env-file $(ENV_FILE) exec acados python -c \
	  "import csv,glob,statistics as st; \
f=sorted(glob.glob('/out/*_control_trace.csv'))[-1]; \
r=list(csv.DictReader(open(f))); \
ok=sum(1 for x in r if x['solver_status']=='0'); \
a=[float(x['a_mps2']) for x in r]; d=[float(x['delta_rad']) for x in r]; \
print('file',f,'frames',len(r),'solved_ok',ok); \
print('a[min,max]',min(a),max(a),'delta[min,max]',min(d),max(d))"
