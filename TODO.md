# TODO（エージェントは上から順に 1 項目ずつ）

状態: `[ ]` 未着手 / `[~]` 作業中 / `[x]` 完了（完了条件を確認済み） / `[!]` 止まっている（理由を書く）

## Phase A: 動作確認（基準値を取る）
- [x] A1 環境の事前確認 — 完了条件: `make gpu-status` とビルド済みイメージの環境確認（torch/CUDA/numpy/主要ライブラリ）を `docs/baseline.md` に記録
  - 2026-12-01 人間の判断で完了条件を変更（元は「各コンテナの `verify_env.py`」。b2dzoo / sparsedrivev2 は未ビルドのため、ビルド後に実行する）
- [x] A2 UniAD mini 開ループ — `make eval-mini` / 完了条件: L2・衝突率・コミットハッシュを `docs/baseline.md` に記録
  - prepare-mini を飛ばして `make up-uniad2 eval-uniad-openloop` で実行。`prepare_mini_data.sh` にデータを移動しかけるバグがあった（修正済み。baseline.md の A2 を参照）
- [x] A3 VAD mini 開ループ — `make eval-vad` / 完了条件: A2 と同じ形式で記録（mini infos が作れなければ `[!]`）
  - `make eval-vad VAD_TEST_SCRIPT=tools_cosim/vad_test_safe.py` で planning の L2・衝突率を記録（mini では上流 evaluate が 0 除算で落ちるため wrapper を使用）
  - 残った問題: vad イメージに `similaritymeasures` がなく、検出・地図の指標は出ない。`prepare_data.sh` / `prepare_mini_data.sh` がコンテナ未起動時に info を作り直すバグは agent/fix-prepare-scripts で修正済み（version 確認の前にコンテナを起動し、既存 pkl が違う・読めないときは上書きせずエラーで止める）
- [x] A4 計画の書き出し + LQR 追従 — `export-plan-uniad`, `export-plan-vad`, `cosim-*-lqr`, `summarize_cosim.py` / 完了条件: solve 率・飽和率を記録
  - solve 率は両方 100%。最初に見えた高い飽和率と操舵の符号の偏りは run_cosim.py の状態持ち越しのバグが原因だった。直して replay を取り直した（9a92fc6、baseline.md の A4）
- [x] A5 acados 追従との比較 — `--controller acados`, `rollout_tracking.py` / 完了条件: LQR との比較表
  - 比較表は baseline.md の A5。acados イメージの t_renderer 不足、cosim-uniad/vad が LQR で動いていたバグ、replay の状態持ち越しを修正（replay は 9a92fc6 で取り直し）

## Phase B: テストとリファクタリング
- [x] B1 CPU だけの CI — `.github/workflows/ci.yml` / 完了条件: pytest・compose config・`make -n`・shellcheck・hadolint が通る
  - 2026-12-02 ローカルで確認: pytest（scripts/tests、Python 3.8 / 3.11 のコンテナで 33 passed・2 skipped。skip は既存テストの「docker compose が無い」条件で、GitHub のランナーでは実行される）、compose config 6 通り、make -n 11 ターゲット、shellcheck（追跡されている .sh 17 本）、hadolint（Dockerfile 13 本、error 以上で失敗）がすべて通る。workflow の static ジョブは git archive したきれいなツリーで再現して確認。
  - GitHub Actions 上ではまだ動かしていない（push していない）。
  - `closedloop/tests` は Bench2DriveZoo サブモジュールに依存していて収集で落ちるので、CI の pytest には入れていない。B2 で自己完結にしたら ci.yml に足す。
  - 直した lint の指摘: AlpaMayo/GCP/Dockerfile の `>=` に引用符がなく、シェルのリダイレクトになってバージョン制約が無視されていた（hadolint SC2261）。ほかに shellcheck の小さな指摘 3 ファイル。
- [x] B2 `closedloop/tests` の自己完結化 — 完了条件: サブモジュール無しで pytest が通る
  - 2026-12-02: 依存していたのは Bench2DriveZoo の `team_code/pid_controller.py` だけ。サブモジュールが固定している SHA（498c1f7）のファイルを改変せずに `closedloop/tests/_upstream/` に置き、出典・SHA・sha256・ライセンス（CC BY-NC-ND 4.0）は `NOTICE.md` に書いた（人間の判断で「改変しないコピーを置く」を選択）。サブモジュールがあるときは上流のファイルを使う。
  - 確認: git archive したきれいなツリー（サブモジュール無し）で、Python 3.8 / 3.11 とも `pytest scripts/tests closedloop/tests` が 47 passed・2 skipped（skip は既存の「docker compose が無い」条件）。ホストでは 49 passed。ci.yml の pytest に closedloop/tests を追加。
- [x] B3 参照値生成の golden テスト — 4 実装（uniad_vad_acados_mpc / lqr_tracker / trajectory_tracker / rollout_tracking）/ 完了条件: 現状の出力を固定、差分を `docs/reference_diff.md` に記述。**どれを正とするかは人間が決める → ここで止まる**
  - 2026-12-02: 4 実装の現在の出力を golden に固定（`tests/golden/reference_{acados_mpc,lqr,b2d,rollout}.npz`、13 ケース。生成は `tests/golden/make_golden.py` を 1 回だけ）。テストは `tests/test_golden_plan_to_reference.py`（rtol=1e-6, atol=1e-9）。CI の pytest に追加。
  - 確認: きれいなツリーで Python 3.8 / 3.11 とも 100 passed・2 skipped（casadi・acados 無し）。acados コンテナ（本物の casadi、numpy 2.2）でも golden と全ケース一致。
  - 差分は `docs/reference_diff.md`。acados_mpc と lqr は同一。違いは v[0] の扱い、ψ の unwrap、停止中の ψ、計画より長い Tf の扱い、NaN の広がり方。
  - 回答（2026-12-02）: v[0] は現在速度で上書き、ψ は unwrap、停止中は直前の向きを保つ、Tf は予測ホライズンだけに使い足りない分は外挿、NaN は入力で弾く。`docs/reference_diff.md` の「決定」に記録。
- [x] B4 共通パッケージ `adenv/control` 抽出 — 完了条件: B3 の golden が全部通る、A4 の結果が一致
  - 2026-12-02: `adenv/control/reference.py` に共通化し、4 実装が呼ぶようにした（1a1668b）。acados と b2dzoo のイメージに adenv/ を COPY、compose.b2dzoo.yml でマウント。
  - golden: 人間の判断で B3 の golden は作り直さず、決定の影響を受けない組は B3 の golden と一致、影響を受ける組（理由付きで列挙）は違うことを確認。共通関数は `reference_unified.npz` で固定。きれいなツリーで Python 3.8 / 3.11 とも 160 passed・2 skipped（skip は既存の条件）。compose config・make -n も通る。
  - A4 との一致: LQR の replay は UniAD・VAD とも全フレーム一致（差 ≤ 1e-14）。
  - 変わった結果（baseline.md の B4）: VAD acados の replay が 18 フレーム（停止中の向きの保持と、acados の warm start による伝播）。rollout の LQR がほぼ全フレーム（v[0] の上書き）。VAD LQR の rollout でフレーム 14・15 に失敗（自車が止まると LQR が v = 0 で線形化できない）。
- [x] B5 `plan.npz` 仕様と検証関数 — 完了条件: `docs/plan_npz_spec.md`、3 か所で共有
  - 2026-12-02: 仕様 `docs/plan_npz_spec.md`（実際に使われていた形式をそのまま仕様にした。キーは `token` / `dt_wp`）、検証関数 `adenv/plan_npz.py`（`validate_plan_arrays` / `load_plan_npz` / `save_plan_npz`。NaN・原点でない先頭・形の不一致などを ValueError）。
  - 共有している場所: extract_plan.py（書く）、navsim_plan_io.py（書く・読む）、run_cosim.py（読む）、rollout_tracking.py（読む）の 4 か所。adenv を tools_cosim の親にマウント（uniad2 / vad / sparsedrive / sparsedrivev2）、acados は /workspace/mpc/adenv にライブでマウント。
  - 確認: 184 passed（既存テストは変更なし）。A4 の実際の plan.npz は検証を通る。replay・rollout（LQR）の出力は B5 前と同一。uniad2・vad コンテナで extract_plan.py を A4 の推論結果に対して実行し、検証を通り、既存のキーは A4 の plan と同一（dt_wp が増えただけ）。
  - 注意: AGENTS.md の plan.npz の記述（`tokens`, `dt`）は実際のキー（`token`, `dt_wp`）と違う。AGENTS.md にはこのリポジトリで未コミットの変更があるので、エージェントは直していない。
- [x] B6 構成整理（Dockerfile 移動・旧ファイル削除）— 完了条件: 全 compose の `config -q` と `verify_env.py` が通る
  - 2026-12-02（人間の判断: restructure.sh の計画どおりに移す、削除は「参照の無い Docker/Makefile」「tools_cosim/dump_plan.py」「旧 Hydra-NeXt 閉ループ一式」、verify_env はビルド済みイメージで代用）。
  - 削除（f14751e）: Dockerfile.closedloop と compose の hydranext / carla-server、eval-closedloop-legacy など。Dockerfile.uniad、Makefile.multimodel、Makefile.sparsedrive。**tools_cosim/dump_plan.py は git で追跡されていなかったので消していない**（消すと戻せないので再確認待ち。今は src/tools_cosim/dump_plan.py）。
  - 移動（1ad42cc）: docker/<name>.Dockerfile、compose/、make/*.mk、src/control/、src/tools_cosim/、src/adenv/、scripts/、docs/、requirements/。compose はすべて `--project-directory .` で呼ぶ（config で確認: context もマウント元もルート基準）。未追跡のファイルは動かしていない。`.env` は触っていない。
  - 確認: compose config 6 通り、make -n、shellcheck、hadolint が通る。きれいなツリーで Python 3.8 / 3.11 とも 182 passed・2 skipped。make -f Makefile.runs check も通る。acados の replay・rollout 8 ファイルが移動前と同一。uniad2・vad コンテナで extract_plan.py の出力が B5 と同一。make prep-uniad / prep-vad は読み飛ばし（info は不変）。
  - verify_env.py の代わり: 移した Dockerfile でビルド済みのイメージを再ビルド。base はキャッシュで同一、acados は新しい adenv を含めて成功。uniad2・vad は別ビルダーで作られていてキャッシュが無く作り直しになった（成功。uniad2:b6-test / vad:b6-test として残し、:latest は基準値を取った元のイメージに戻した）。algengine はキャッシュ無しだと mmcv の _ext の import で失敗する既存の問題があり、uniad2 と同じ修正（cd /tmp）で algengine:b6-test のビルドと GPU での import を確認（algengine:latest は置き換えていない）。b2dzoo・sparsedrivev2・sparsedrive・simengine は未ビルドのまま（A1 と同じ）。
  - 2026-12-02 人間の判断: uniad2 / vad / algengine の :b6-test を :latest にした（以前の :latest は uniad2 fe3e7db70c22、vad abb518152710、algengine 172cbde24690。タグは外れたがイメージは残っている）。A2・A3 の基準値は新しいイメージで取り直した（2026-12-02。A2 は L2@2.0s/3.0s が 1e-3 未満だけ違い許容範囲内、A3 は全桁同じ。baseline.md の「A2・A3 の取り直し」）。 src/tools_cosim/dump_plan.py は残す（git には入れない）。
  - 残り: AGENTS.md のパスの記述（compose.<x>.yml、run_cosim.py、tools_cosim/ など）は古い。AGENTS.md にはこのリポジトリで未コミットの変更があるので、エージェントは直していない。.env に COMPOSE_FILE を書いている場合は compose/ 付きのパスに直す必要がある。
- [x] B7 Makefile 整理・`make help` 自動生成
  - 2026-12-02: make help を自動生成にした（make/help.mk。ターゲット行末の `## 説明` と `##@ 見出し` を集める。HELP_FILTER=<正規表現> で絞り込み、b2d-help / sv2-help は接頭辞で絞った一覧）。130 ターゲットに説明を付けた（内部用の gpu-check-% と b2d-dirs は除く）。
  - 整理: 効いていなかった重複定義を削除（VAD_CONFIG / VAD_CKPT が 4 か所、DATA_ROOT、N / TF / WB。実際に効いていた値は変えていない。VAD_CONFIG は VAD_base_stage_2.py）。`prep-*` の 1 行レシピを 2 行に分けた。B6 で直し損ねた cosim-smoke の `lqr_tracker.py` → `src/control/lqr_tracker.py`。
  - 確認: 131 ターゲットの `make -n` の出力を整理の前後で比較し、違うのは help / b2d-help / sv2-help / cosim-smoke だけ（ほかは `$(shell date)` の時刻だけの差）。`tests/test_make_help.py`（説明の無いターゲットが無いこと、make help に全部載ること）を CI に追加。
- [x] B8 ドキュメント一本化
  - 2026-12-02（人間の判断: README は短い入口に書き直す、英語版と日本語版は両方残す、AD_env_evaluation_map.md はルートに残す）。
  - README.md（英語）と README_jp.md（日本語）を短い入口に書き直した: できること、必要なもの、はじめかた（make help ほか）、compose の使い方（--project-directory .）、構成、ドキュメント一覧、テスト。以前の README（ホスト venv の構築手順）は docs/legacy/venv_setup_en.md・venv_setup_jp.md に移し、冒頭に注記を付けた。
  - 古い記述を直した: AD_env_evaluation_map.md の出典、environment-and-build.md のファイル一覧（削除した Dockerfile.closedloop・Makefile.*）、carla-server の記述（B6 で削除と明記）。
  - CLAUDE.md の「make check」が動かなかった（check は Makefile.runs にしか無い）ので、Makefile に check を足した（Makefile.runs の check を呼ぶ）。
  - 確認: Markdown の相対リンク切れなし、README のコマンドはすべて実在、make check・tests/test_make_help.py が通る。
  - 残り: AGENTS.md のパスの記述は古い（未コミットの変更があるのでエージェントは直していない）。

## Phase C: 機能追加
- [ ] A6 CARLA 閉ループのスモーク（dev10, pid / lqr）
- [ ] C1 全系統の指標を 1 つの表に集約
- [ ] C2 UniAD/VAD の追従後再採点
- [ ] C3 閉ループでの acados 本格対応
