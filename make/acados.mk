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

# ---- C2: 追従後の軌跡で開ループ指標を計算し直す（score-sv2-tracked の UniAD / VAD 版） --------
# record-planning-*: 通常の評価と同じ推論を、指標の入力（正解軌跡・占有グリッド・正解の箱）を記録しながら回す（GPU）。
# score-tracked-*  : 記録した入力で、計画そのままと追従後（rollout_tracking.py の npz）を同じ上流の指標で採点（CPU）。
#   CTRL=identity は「計画どおりに走る追従器」。元の開ループ指標と一致することの確認に使う。
# 計画とフレームの対応は score_tracked.py が確かめる（plan.npz と記録した予測が一致しなければ止まる）。
CTRL ?= lqr
SCORE_TRACKED = python tools_cosim/score_tracked.py
# 結果の JSON の置き場所（control/ は root 所有で、acados コンテナからしか書けない）
SCORE_OUT ?= $(PLANS)
# UniAD は --eval で通常の開ログの表も出す（CTRL=identity の値と突き合わせるため。uniad_dist_eval.sh と同じ）
UNIAD_REC_EVAL ?= --eval bbox
record-planning-uniad: prep-uniad ## UniAD の開ループ指標の入力を記録（GPU。plans/uniad_planning_inputs.npz）
	$(PLAN_COMPOSE) --env-file $(ENV_FILE) up -d uniad2
	$(PLAN_COMPOSE) --env-file $(ENV_FILE) exec uniad2 bash -c \
	  "cd /workspace/UniAD && mkdir -p work_dirs && rm -f work_dirs/uniad_planning_inputs.npz && \
	   CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=29511 \
	     tools_cosim/record_planning_inputs.py uniad work_dirs/uniad_planning_inputs.npz \
	     tools/test.py $(UNIAD_PLAN_CFG) $(UNIAD_PLAN_CKPT) --launcher pytorch --out work_dirs/uniad_results_rec.pkl $(UNIAD_REC_EVAL) && \
	   test -s work_dirs/uniad_planning_inputs.npz && \
	   python tools_cosim/extract_plan.py --in work_dirs/uniad_results_rec.pkl --out work_dirs/uniad_plan_rec.npz"
	$(PLAN_COMPOSE) --env-file $(ENV_FILE) cp uniad2:/workspace/UniAD/work_dirs/uniad_planning_inputs.npz $(PLANS)/uniad_planning_inputs.npz
	$(PLAN_COMPOSE) --env-file $(ENV_FILE) cp uniad2:/workspace/UniAD/work_dirs/uniad_plan_rec.npz $(PLANS)/uniad_plan_rec.npz
	@echo "✓ $(PLANS)/uniad_planning_inputs.npz, uniad_plan_rec.npz（同じ推論の計画。rollout-rec-uniad で追従させる）"

record-planning-vad: prep-vad ## VAD の開ループ指標の入力を記録（GPU。plans/vad_planning_inputs.npz）
	$(PLAN_COMPOSE) --env-file $(ENV_FILE) up -d vad
	$(PLAN_COMPOSE) --env-file $(ENV_FILE) exec vad bash -c \
	  "cd /workspace/VAD && mkdir -p work_dirs && rm -f work_dirs/vad_planning_inputs.npz && \
	   CUDA_VISIBLE_DEVICES=0 python tools_cosim/record_planning_inputs.py vad work_dirs/vad_planning_inputs.npz \
	     tools/test.py $(VAD_CONFIG) $(VAD_CKPT) --launcher none --tmpdir tmp --out work_dirs/vad_results_rec.pkl $(VAD_TEST_OPTS) && \
	   test -s work_dirs/vad_planning_inputs.npz && \
	   python tools_cosim/extract_plan.py --in work_dirs/vad_results_rec.pkl --out work_dirs/vad_plan_rec.npz"
	$(PLAN_COMPOSE) --env-file $(ENV_FILE) cp vad:/workspace/VAD/work_dirs/vad_planning_inputs.npz $(PLANS)/vad_planning_inputs.npz
	$(PLAN_COMPOSE) --env-file $(ENV_FILE) cp vad:/workspace/VAD/work_dirs/vad_plan_rec.npz $(PLANS)/vad_plan_rec.npz
	@echo "✓ $(PLANS)/vad_planning_inputs.npz, vad_plan_rec.npz（同じ推論の計画。rollout-rec-vad で追従させる）"

# 記録と同じ推論の計画（*_plan_rec.npz）を追従器で走らせる（acados コンテナ。A5 の rollout と同じ設定）
rollout-rec-%: up-acados ## 記録と同じ推論の計画を追従器で走らせる（rollout-rec-uniad / rollout-rec-vad、CTRL=lqr|acados）
	$(AC_COMPOSE) --env-file $(ENV_FILE) exec acados \
	  python /workspace/tools_cosim/rollout_tracking.py --controller $(CTRL) \
	    --plan /data/plans/$*_plan_rec.npz --out /out/$*_tracked_$(CTRL)_rec.npz --csv /out/$*_tracked_$(CTRL)_rec.csv \
	    --wheelbase $(WB)

# $(1)=uniad|vad, $(2)=サービス名, $(3)=コンテナ内の作業ディレクトリ
define SCORE_TRACKED_RULE
	$(PLAN_COMPOSE) --env-file $(ENV_FILE) up -d $(2)
	$(PLAN_COMPOSE) --env-file $(ENV_FILE) exec $(2) mkdir -p $(3)/work_dirs/score_tracked
	$(PLAN_COMPOSE) --env-file $(ENV_FILE) cp $(PLANS)/$(1)_planning_inputs.npz $(2):$(3)/work_dirs/score_tracked/inputs.npz
	$(PLAN_COMPOSE) --env-file $(ENV_FILE) cp $(PLANS)/$(1)_plan_rec.npz $(2):$(3)/work_dirs/score_tracked/plan.npz
	$(if $(filter identity,$(CTRL)),,$(PLAN_COMPOSE) --env-file $(ENV_FILE) cp $(CONTROL)/$(1)_tracked_$(CTRL)_rec.npz $(2):$(3)/work_dirs/score_tracked/tracked.npz)
	$(PLAN_COMPOSE) --env-file $(ENV_FILE) exec $(2) bash -c \
	  "cd $(3) && CUDA_VISIBLE_DEVICES= $(SCORE_TRACKED) $(1) --inputs work_dirs/score_tracked/inputs.npz \
	     --plan work_dirs/score_tracked/plan.npz \
	     --tracked $(if $(filter identity,$(CTRL)),identity,work_dirs/score_tracked/tracked.npz) \
	     --out work_dirs/score_tracked/$(1)_score_tracked_$(CTRL).json"
	$(PLAN_COMPOSE) --env-file $(ENV_FILE) cp $(2):$(3)/work_dirs/score_tracked/$(1)_score_tracked_$(CTRL).json $(SCORE_OUT)/$(1)_score_tracked_$(CTRL).json
	@echo "✓ $(SCORE_OUT)/$(1)_score_tracked_$(CTRL).json"
endef

score-tracked-uniad: ## UniAD の計画と追従後の軌跡を同じ指標で採点（CPU。CTRL=lqr|acados|identity）
	$(call SCORE_TRACKED_RULE,uniad,uniad2,/workspace/UniAD)

score-tracked-vad: ## VAD の計画と追従後の軌跡を同じ指標で採点（CPU。CTRL=lqr|acados|identity）
	$(call SCORE_TRACKED_RULE,vad,vad,/workspace/VAD)

# ---- C4: 停止線の制約（オフライン。docs/c4_traffic_rules.md） ------------------------------
# traffic-areas  : nuScenes の stop_line を各フレームの計画の座標に（uniad2。トークンは UniAD の計画から、
#                  VAD の記録した正解軌跡で座標と順番を確かめる）
# traffic-rollout: VAD の計画を、制約なし・あり（停止線の手前で止まるよう時間を付け直す）で追従させて比べる（acados）
traffic-areas: ## nuScenes の停止線を計画の座標に（plans/stop_areas.npz。C4）
	$(PLAN_COMPOSE) --env-file $(ENV_FILE) up -d uniad2
	$(PLAN_COMPOSE) --env-file $(ENV_FILE) exec uniad2 mkdir -p /workspace/UniAD/work_dirs/c4
	$(PLAN_COMPOSE) --env-file $(ENV_FILE) cp $(PLANS)/uniad_plan_rec.npz uniad2:/workspace/UniAD/work_dirs/c4/plan.npz
	$(PLAN_COMPOSE) --env-file $(ENV_FILE) cp $(PLANS)/vad_planning_inputs.npz uniad2:/workspace/UniAD/work_dirs/c4/vad_inputs.npz
	$(PLAN_COMPOSE) --env-file $(ENV_FILE) exec uniad2 bash -c "cd /workspace/UniAD && python tools_cosim/nusc_stop_areas.py \
	  --dataroot data/nuscenes --version v1.0-mini --plan work_dirs/c4/plan.npz --out work_dirs/c4/stop_areas.npz \
	  --check-gt work_dirs/c4/vad_inputs.npz"
	$(PLAN_COMPOSE) --env-file $(ENV_FILE) cp uniad2:/workspace/UniAD/work_dirs/c4/stop_areas.npz $(PLANS)/stop_areas.npz

traffic-rollout: up-acados ## 停止線の制約なし・ありで VAD の計画を追従（CTRL=lqr|acados。control/vad_traffic_$(CTRL).json）
	$(AC_COMPOSE) --env-file $(ENV_FILE) exec acados python /workspace/tools_cosim/traffic_rollout.py \
	  --plan /data/plans/vad_plan_rec.npz --areas /data/plans/stop_areas.npz --controller $(CTRL) \
	  --out /out/vad_traffic_$(CTRL).json --wheelbase $(WB)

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
