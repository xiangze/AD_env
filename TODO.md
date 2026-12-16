# TODO（エージェントは上から順に 1 項目ずつ）

状態: `[ ]` 未着手 / `[~]` 作業中 / `[x]` 完了（完了条件を確認済み） / `[!]` 止まっている（理由を書く）

## Phase A: 動作確認（基準値を取る）
- [ ] A1 環境の事前確認 — 完了条件: `make gpu-status` と各コンテナの `verify_env.py` の結果を `docs/baseline.md` に記録
- [ ] A2 UniAD mini 開ループ — `make eval-mini` / 完了条件: L2・衝突率・コミットハッシュを `docs/baseline.md` に記録
- [ ] A3 VAD mini 開ループ — `make eval-vad` / 完了条件: A2 と同じ形式で記録（mini infos が作れなければ `[!]`）
- [ ] A4 計画の書き出し + LQR 追従 — `export-plan-uniad`, `export-plan-vad`, `cosim-*-lqr`, `summarize_cosim.py` / 完了条件: solve 率・飽和率を記録
- [ ] A5 acados 追従との比較 — `--controller acados`, `rollout_tracking.py` / 完了条件: LQR との比較表

## Phase B: テストとリファクタリング
- [ ] B1 CPU だけの CI — `.github/workflows/ci.yml` / 完了条件: pytest・compose config・`make -n`・shellcheck・hadolint が通る
- [ ] B2 `closedloop/tests` の自己完結化 — 完了条件: サブモジュール無しで pytest が通る
- [ ] B3 参照値生成の golden テスト — 4 実装（uniad_vad_acados_mpc / lqr_tracker / trajectory_tracker / rollout_tracking）/ 完了条件: 現状の出力を固定、差分を `docs/reference_diff.md` に記述。**どれを正とするかは人間が決める → ここで止まる**
- [ ] B4 共通パッケージ `adenv/control` 抽出 — 完了条件: B3 の golden が全部通る、A4 の結果が一致
- [ ] B5 `plan.npz` 仕様と検証関数 — 完了条件: `docs/plan_npz_spec.md`、3 か所で共有
- [ ] B6 構成整理（Dockerfile 移動・旧ファイル削除）— 完了条件: 全 compose の `config -q` と `verify_env.py` が通る
- [ ] B7 Makefile 整理・`make help` 自動生成
- [ ] B8 ドキュメント一本化

## Phase C: 機能追加
（前提: Phase A の A1〜A5 と、Phase B の B1〜B5 が `[x]`。各項目の「前提」が `[x]` でなければ着手しない）

- [x] A6 CARLA 閉ループのスモーク — `make b2d-matrix`（dev10 ルート、pid / lqr）
  - 2026-12-02 人間の判断で「全部やる」（b2dzoo ビルド、CARLA と重みのダウンロード、dev10 を pid / lqr で）。始める前に止まった:
    1. ディスクの空きが 11 GB（/ = /mnt/data、782 GB 中 748 GB 使用、99%）。CARLA 0.9.15 だけで約 20 GB、b2dzoo イメージはさらに数十 GB 要る。
    2. `make b2d-dirs` が作る /mnt/data/carla/0.9.15、/mnt/data/b2d_eval、/mnt/ckpts/b2dzoo、/mnt/ckpts/hydranext/infos は、親が root 所有でエージェントには作れない。
  - 2026-12-02 再開: 人間の指示で古いイメージ 7 つ（docker rmi）と buildx ビルダー cuda のキャッシュ（47.5 GB、docker buildx prune）を消して空き 70 GB。ディレクトリは人間が作成。
  - 2026-12-02 停止: b2d-build は成功（b2dzoo:latest 2cc1429aabee, 18.3 GB）。b2d-carla の展開中にルート（/mnt/data も同じパーティション）が満杯（空き 23 MB）になり失敗。原因: ビルドでビルダー cuda のキャッシュが再び 27.9 GB、CARLA の tar.gz（8.4 GB）を展開し終わるまで残す作り、展開途中の CARLA で 26 GB。b2d-weights は未実行。質問: 空きをどう作るか（ログ logs/agent/A6-*.log）
  - 2026-12-02 再開 2: 人間の指示でビルダー cuda のキャッシュ（27.9 GB）を再度消して空き 26 GB。誤って uniad-worldengine-base:latest を docker rmi した（uniad2・algengine と層を共有しているので空きは増えず、動いているイメージには影響なし。ただし uniad2 / algengine / simengine を作り直すときは先に `make build-base` が要る）。実行中: make b2d-carla → b2d-weights（空き 5 GB 未満で止める見張り付き）
  - 2026-12-02 再開 3: b2d-carla が exit 2。原因は install_carla.sh が「CarlaUE4.sh があれば展開済み」とみなしていたこと（1 回目の途中で CarlaUE4.sh だけ出ていたので本体の展開を飛ばし、PythonAPI が無い）。展開完了の目印 .carla_extracted で判定し、ImportAssets.sh が残す AdditionalMaps の tar（約 7 GB）を消すよう直した。イメージに焼き込まれているので、今回は直したスクリプトを bind mount して実行（次の b2d-build で反映）。実行中: install_carla.sh（修正版）→ make b2d-weights
  - 2026-12-02 b2d-verify（uniad_tiny・hydranext とも全項目 OK、ログ logs/agent/A6-b2d-verify.log）・b2d-test（14 passed）通過。20:15 に dev10 / pid を始めた
  - 2026-12-02 21:40 中断: CARLA が起動せず（出力なしで exit 1）、評価器が 10 分のタイムアウトを 8 回繰り返して 0/10 ルート。原因: NVIDIA Container Toolkit が入れる Vulkan の ICD（/etc/vulkan/icd.d/nvidia_icd.json）が libGLX_nvidia を指しており、X の無いコンテナでは ERROR_INCOMPATIBLE_DRIVER（ドライバ 580）。libEGL_nvidia を指す docker/b2dzoo/nvidia_icd_egl.json を compose/b2dzoo.yml で全サービスに mount し、VK_ICD_FILENAMES で選ぶようにした（CARLA 0.9.15 起動・接続を確認、VRAM 約 6 GB）。verify_env.py の Vulkan チェックは vulkaninfo が失敗しても OK と出していた（1.2.131 に --summary が無い）ので、失敗なら FAIL にした（イメージに焼き込みなので次の b2d-build で反映、今回は docker cp で確認）。
  - 2026-12-02 21:55 再開 → 22:1x 停止（VRAM 不足）: CARLA は起動し RouteScenario_3514 の走行まで進んだが、モデルが torch.cuda.OutOfMemoryError（544 MiB を確保できず、空き 16 MiB、PyTorch 予約 1.58 GiB）で AgentError、ルートは FAILURE。GPU 12 GB の内訳: デスクトップ（Xorg 607 MB、gnome-shell 115 MB、VS Code 226 MB、ブラウザ系 495 MB）で約 1.5 GB、CARLA 約 7 GB、残り約 2 GB にモデルが入らない。指示どおり [!] で止める。ログ logs/agent/A6-eval-pid.log、/mnt/data/b2d_eval/uniad_tiny_pid_dev10/。
  - 質問: どれで続けるか。(a) CARLA を -quality-level=Low で動かす（VRAM が大きく減るが、カメラ画像が学習時の Epic と変わるので公表値とは比べられない。pid と lqr の比較には使える）。(b) デスクトップのアプリを閉じる・ログアウトして約 0.8〜1.5 GB 空ける（足りるかは試さないと分からない）。(c) 別の GPU / マシンで動かす。(d) A6 はここで止めて C に進む。
  - 2026-12-02 人間の判断で (b)。デスクトップ側の GPU 使用が 1524 → 695 MiB（約 830 MB 空いた）。実行中: make b2d-eval ALGO=uniad_tiny ROUTES=dev10 CONTROLLER=pid TAG=uniad_tiny_pid_dev10_r2 → lqr（TAG=…_r2）→ b2d-compare 2026-12-02 再開（OOM で失敗した uniad_tiny_pid_dev10/ は RESUME で引き継がないよう別ディレクトリに）
  - 2026-12-02 (b) でも VRAM 不足: RouteScenario_3514 で再び OutOfMemoryError（544 MiB を確保できず、空き 335 MiB、PyTorch 予約 2.11 GiB）。前回より約 320 MB 先まで進んだが足りない。残りのデスクトップ分（Xorg 約 400 MB、gnome-shell 約 90 MB、VS Code 約 120 MB）はこのセッションを止めないと空けられない。質問: (a) -quality-level=Low にするか、(c)/(d) か。
  - 2026-12-02 人間の判断で (a)。run_closedloop.sh に CARLA_QUALITY=Low|Epic を追加（評価器は $CARLA_ROOT/CarlaUE4.sh を固定引数で起動するので、-quality-level を足す wrapper に CARLA_ROOT を向ける。既定 TAG に _low）。make b2d-eval CARLA_QUALITY=Low で渡る。docker/b2dzoo/tools を compose で live mount にした（イメージを作り直さずに直せる）。Low・1600x900 カメラ 6 台で GPU 使用 5.9 GB（デスクトップ込み）。**Low の結果は Low 同士でしか比べない**（学習データは Epic）。2026-12-02 22:27 に dev10 / pid / Low を開始
  - 2026-12-03 00:10 停止: Low で 3 ルート（3514・3255・26405、すべて FAILURE。完走率 3.1% / 97.4% / 33.3%）を走ったあと、4 本目の RouteScenario_25381（Town05）で走行開始直後に CARLA が Signal 11（segfault）。再起動しても同じルートで即座に落ちる（20 回 × 10 分のタイムアウトを待つことになるので止めた）。切り分け（CARLA 単体、1600x900 カメラ 6 台、同期モード）: **Low だと Town03・Town05・Town11・Town12 で必ず segfault**（霧の有無に関係なし）、Town04・Town13・Town15 は動く。Epic なら Town05 も動く（ただしモデルと一緒だと VRAM 不足）。dev10 のうち Low で走れるのは 5 本（3514, 3255, 26405, 27494, 28198）。結果 /mnt/data/b2d_eval/uniad_tiny_pid_dev10_low/（3/10 記録）
  - 質問: (a) Low で走れる 5 本だけのルートファイルで pid / lqr を比べる、(b) Epic のまま VRAM を減らす工夫を試す（PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb で断片化を減らす、UE4 のテクスチャストリーミングのプールを小さくする。効くかは試さないと分からない）、(c) A6 はここで止める、のどれにするか
  - 2026-12-03 人間の判断で (b)。PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64 で、Epic の CARLA と uniad_tiny が 12 GB に載った（RouteScenario_25381、Town05、400 フレーム・ゲーム時間 20 s を OOM なしで走行。GPU 使用の最大 11878 MiB、デスクトップ込み。ログ logs/agent/A6-exp1-split64.log）。make/b2dzoo.mk の B2D_ALLOC_CONF（既定 max_split_size_mb:64）で b2d-eval に渡し、run_info.txt に記録する。余裕は約 400 MiB しかない。
  - 2026-12-03 00:40 dev10 / Epic を始めたが、最初の RouteScenario_3514（Town13。大きい地図で CARLA 単体 9.47 GB）で再び OOM（544 MiB に対して空き 538.8 MiB、5 MiB 足りない）。落ちたのは ResNet の batch norm（6 カメラ分の活性 6×256×232×400×4 B ≈ 570 MB）。UE4 のテクスチャプールを -ini / -ExecCmds で小さくしても CARLA の使用量は変わらなかった。
  - 対策: closedloop/team_code/ad_agent_base.py に B2D_BACKBONE_CHUNK（画像 backbone をカメラ k 台ずつ回し、出力は確保済みの配列に書く）。uniad_tiny の実物で確認: k=2 で出力はビット単位で同じ、backbone のピーク 1768 → 1091 MiB（k=1 は cuDNN のアルゴリズムが変わり相対 3e-4 ずれるので使わない）。make の既定 B2D_BACKBONE_CHUNK=2、run_info.txt に記録。テスト closedloop/tests/test_backbone_chunk.py（numpy で、torch 不要）
  - 2026-12-03 01:20 epic2: backbone は通ったが、最初のフレームの torch.linalg.inv で CUSOLVER_STATUS_INTERNAL_ERROR（cuSOLVER のハンドルを作る分の GPU メモリが無い）。agent の setup で cuSOLVER / cuBLAS / cuDNN のハンドルを先に作るようにして epic3 で再開
  - 2026-12-03 02:06 人間がブランチを master に切り替えた直後に、エージェントが make b2d-test（b2d-up を含む）を流し、master の compose で b2d コンテナが作り直されて評価が中断した（pid は 2 本記録済みのところ）。agent/A6-carla-smoke に戻し、C1 ブランチにあった A6 のコミット 4 つを cherry-pick、コンテナを作り直して RESUME で再開した
  - 2026-12-03 09:00 完了: pid DS 48.82 / SR 0 % / 完走 7/10、lqr DS 23.86 / SR 0 % / 完走 3/10、GPU 使用の最大 11904 MiB。詳細は docs/baseline.md の A6。lqr が pid より明らかに悪い原因は C3 で調べる
  - 前提: B4
  - 完了条件: DS・SR・route 完走数・VRAM 使用量の最大値を `docs/baseline.md` に記録
  - 懸念: RTX 3080 Ti（12GB）で CARLA とモデルを同時に載せると足りない可能性。足りなければ `CARLA_EXTERNAL=1` や低解像度設定を試し、それでも駄目なら `[!]`

- [x] C1 全系統の指標を 1 つの表に集約
  - 2026-12-03 完了: `src/tools_eval/collect_metrics.py`（`tools_eval/` は B6 の構成に合わせて `src/` の下）、`make collect-metrics`、入力 `docs/metrics_sources.json`、出力 `docs/metrics_table.{csv,json}`、定義 `docs/metrics.md`。`tests/test_collect_metrics.py` 21 件が通り、docs/baseline.md の A2・A3・A5・B4 の値を再生成できる。列は指定の 7 列に、元の記録を指す `record` を足した。NAVSIM・閉ループは記録がまだ無いので読み方だけ（A6 の結果が出たら sources に足す）
  - 前提: A2〜A5（A6 は任意）
  - 内容: 開ループ（L2・衝突率）、追従（solve 率・飽和率）、NAVSIM（PDMS）、閉ループ（DS・SR）の summary を `tools_eval/collect_metrics.py` で 1 つの CSV/JSON にまとめる。列: 系統, プランナ, 制御器, データ, commit, 指標名, 値
  - 完了条件: `docs/baseline.md` の既存記録から表を再生成でき、ユニットテストが通る
  - 懸念: 指標の定義が系統ごとに違う。同じ名前の列に違う定義の値を入れない（定義を `docs/metrics.md` に書く）

- [x] C2 UniAD/VAD の追従後再採点
  - 2026-12-03 完了: `make record-planning-*` → `rollout-rec-*` → `score-tracked-* CTRL=identity|lqr|acados`。identity で元の開ループ指標と一致（UniAD は同じ推論の表と全桁、VAD は A3 と表示の桁）。計画と追従後の表は docs/baseline.md の C2、`docs/metrics_table.csv` の record=C2。UniAD の pkl の x 符号反転（上流の指標がその場で反転）と、UniAD の推論の揺れ（約 1e-3 m）を見つけた
  - 前提: A4, B5
  - 内容: `score-sv2-tracked` と同じ考え方で、追従後の軌跡（`data/cosim/control`）から L2・衝突を再計算する `make score-tracked-uniad` / `score-tracked-vad`
  - 完了条件: 計画そのままの値と追従後の値を並べた表を `docs/baseline.md` に記録。追従器を恒等写像にしたとき、元の開ループ指標と一致するテストがある
  - 懸念: 開ループの限界（追従誤差が次の観測に戻らない）は残る。結果の解釈にそのことを明記する

- [x] C3 閉ループでの acados 本格対応
  - 2026-12-03 b2dzoo は WITH_ACADOS=0 でビルドしてあり acados が無い。人間の判断で、作り直さずに上に重ねるイメージ（docker/b2dzoo-acados.Dockerfile → b2dzoo-acados:latest、compose は B2D_IMAGE で切り替え）。b2dzoo-acados:latest 6a3aec1cbc2b（acados v0.4.0 + t_renderer 0.0.34、numpy 1.20.0 のまま）
  - 2026-12-03 trajectory_tracker.py: acados が解けないティックは同じ参照を LQR で解く（tracker_mode=lqr_fallback）、LQR も駄目なら PID。ティックの内訳（追従・低速 PID・LQR fallback・PID fallback）と、主の追従器の解く時間（perf_counter、ms）を数え、agent が各ルートの save/<route>/tracker_stats.json に書く。summarize_closedloop.py が summary.json の tracker に集計（fallback 率、solve_ms p50/p99/max）、compare_closedloop.py の表にも出す。コンテナ内の単体確認: 200 ティック全部 acados で解けて p50 0.34 ms / p99 0.57 ms
  - 2026-12-03 完了: dev10 で pid DS 48.82 / lqr 20.47（A6 は 23.86）/ acados 17.32、SR はどれも 0 %。solve p50 / p99: lqr 1.03 / 1.39 ms、acados 0.60 / 0.83 ms（50 ms に十分収まる）。fallback 0 %。追従器が操舵したのはティックの 15〜25 %。詳細は docs/baseline.md の C3
  - 途中で acados の run の評価器が 1 回 segfault（再現せず）。その際 run_closedloop.sh が `| tee` のせいで再起動しなかったのを直した
  - 2026-12-08 人間の判断で、追従器が pid より悪い原因の切り分けを C3a として別項目にした
  - 前提: A6, B4
  - 内容: `B2D_CONTROLLER=acados` を検証・調整する（横方向は MPC、縦方向は既定どおり PID）。solve 失敗時は LQR に切り替える fallback と、その回数のログ
  - 完了条件: dev10 で pid / lqr / acados の 3 通りの DS・SR・solve 時間（p50/p99）を記録。20 Hz（50 ms）の制御周期に p99 が収まる
  - 懸念: solve 時間が周期を超える。fallback が多発すると acados の評価になっていない（fallback 率も記録する）

- [ ] C3a 追従器（lqr・acados）が pid より悪い原因の切り分け
  - 前提: C3
  - 背景: dev10（uniad_tiny）で DS は pid 48.82、lqr 20.47〜23.86、acados 17.32。解く時間・失敗は原因ではない（p99 < 1.4 ms、fallback 0 %）。追従器が操舵したのはティックの 15〜25 % だけで、残りは 1 m/s 未満か短い計画で PID（docs/baseline.md の C3）
  - 内容: 仮説ごとに 1 つだけ変えた run で切り分ける。(1) 低速しきい値 `B2D_MIN_TRACK_SPEED`（例 0.5 / 1 / 3 m/s）、(2) PID ⇄ 追従器の切り替え（切り替え時の操舵の連続性。`steer_rate_max` の効き方を含む）、(3) 参照の作り方（B4 の決定: v[0] を現在速度で上書き、停止中は向きを保つ）、(4) 車両モデルの値（wheelbase 1.327 m、steer_gain）。あわせて、衝突・停止の直前のティックの tracker_mode と操舵をログから集計し、どの切り替えの近くで起きているかを見る
  - 完了条件: 仮説ごとの DS・衝突・停止の表と、効いた要因の結論を docs/baseline.md に記録。pid との差の主な原因が説明できる
  - 懸念: dev10 1 本が約 6 時間、同じ設定でも DS が ±3 程度揺れる（C3 の lqr 取り直し）。run の数は着手前に人間と決める（**run の計画を書いて止まる**）
  - 2026-12-11 着手（人間の指示: C4 の push のあと C3a、そのあと C4 の停止標識）。ログの集計（GPU なし）: `scripts/c3a_tracker_gap.py`。stopline10 の lqr・acados（TRAFFIC=off）は 9・8 ルートで出発 1.5〜7.5 s 後に pid の経路から外れ、その時点は全部追従器が操舵中、うち 5 ルートは pid と逆向き、3・1 ルートは直前 1 s に操舵が上限。決め手は B2D の PID の作り: 計画より目標点（ルートの点）のほうが角度が小さいとき、または計画の終わりの向きが目標点と大きく違って目標点が近いときは、目標点に向けて操舵する（pid_controller.py の use_target_to_aim）。pid の run ではこれが動いているフレームの 23〜37 %、計画と目標点の角度差は中央値 4〜8°。lqr・acados の run では計画がルートから外れて角度差の中央値 22〜79°、PID なら目標点を使うフレームが 49〜74 % なのに、追従器は計画をそのまま追う
  - 追加: `B2D_TRACK_TARGET_GATE=1`（make では `TARGET_GATE=1`、既定 0 で従来どおり）: PID が目標点を向くティックは PID が操舵（tracker_mode "pid_target"、件数は counts["target_gate"]）。テスト 3 件、`make lanelet2-test` 72 件
  - run の計画（質問: この順で回してよいか、本数）: ① lqr + TARGET_GATE=1、stopline10（約 4 h）② acados + TARGET_GATE=1、stopline10（約 4.5 h）。比べる相手は C4 の TRAFFIC=off（pid 33.1 / lqr 4.7 / acados 4.8）。③ ①②で差が大きく縮んだら dev10 で lqr・acados を確認（各約 6 h、C3 の 20.47〜23.86 / 17.32 と比べる）。縮まなければ ③' 仮説 (2)(4)（`B2D_STEER_RATE_MAX` を 0.5、`B2D_MIN_TRACK_SPEED` を 3）を 1 つずつ
  - 2026-12-11 人間の指示: パラメータで改善できそうなので 3 時間程度で試してから計画どおり回す。LQR の Q・R と acados の重み W を環境変数に（`LQR_Q` / `LQR_R` / `MPC_W`、空なら従来の値）。記録済みのフレームを追従器に通し直す `scripts/c3a_replay.py`（開ループの代用指標: pid がうまく走ったフレーム 586 での操舵の差、追従器が外れた run のフレーム 741 での向き）。既定の重みは操舵が強すぎる: pid の |steer| 平均 0.06 に対して lqr 0.29（上限 12 %）、acados 0.61（上限 42 %）。操舵の重みを上げると強さは pid 並み（lqr Q=1,1,1,1 R=0.1,100 で 0.06・上限 0.2 %、acados W=1,1,0.5,2,0.1,50 で 0.10・上限 0.3 %）。ただし向きの一致は重みでは変わらず（lqr 73 %、acados 65〜73 %）、目標点ゲートで 85〜90 %。閉ループの確認: この重みで lqr・acados を `closedloop/routes/c3a4.txt`（pid が良く追従器が出発直後に外れた 4 ルート）で（各約 1.7 h）。そのあと計画どおり ①②③
  - 実行中: `logs/agent/c3a_runs.sh`（ブランチ agent/C3a-C4-runs = C3a + C4-start-stopsign。c3a4 の lqr・acados（調整した重み）→ ① lqr+ゲート → ② acados+ゲート → ③ pid × lanelet2（停止標識の保留）→ b2d-compare）開始 12-11 09:19
  - 2026-12-11 結果（電源断のあと acados の c3a4 は RESUME で再開、`logs/agent/c3a_runs_resume.sh`）: 調整した重みの c3a4 は lqr DS 41.9（既定 4.2、pid 71.6）、acados 5.3（既定 5.2、完走率 25 → 60）。目標点ゲート（既定の重み）は stopline10 で lqr 35.0・RC 63.9（ゲートなし 4.7・28.1）、acados 37.9・RC 68.0（4.8・22.1）で、どちらも pid（33.1・61.6）並み以上。ゲートが効いたティックは追従したティックの 33〜34 %。acados の DS が重みで上がらない件は C9 に

- [~] C4 交通制約の注入
  - 前提: C3
  - 内容: Lanelet2 の地図 → behavior_velocity 相当の処理（停止線・信号・速度制限）→ NMPC の制約（速度上限・停止位置）。まずオフライン追従（`run_cosim.py`）で試し、次に閉ループへ
  - 完了条件: 停止線のあるシナリオで、制約あり・なしの停止位置誤差と違反回数を比較した表
  - 懸念: 範囲が大きい。CommonRoad の試作と二重管理にならないよう、どちらを正とするかを着手前に人間に確認する（**着手前に止まる**）
  - 2026-12-08 着手前の調査を docs/c4_traffic_rules.md に書いた。推奨は「CARLA の地図 API を正（閉ループの違反判定と同じ地図・actor）、nuScenes の stop_line でオフライン、地図の取り出しは差し替えられる provider にして Lanelet2 は後から足せる形」。「CommonRoad の試作」はリポジトリにも隣のフォルダにも見当たらない
  - 質問: 正にするライブラリ（A: CARLA 地図 API / B: Lanelet2 / C: CommonRoad）と、CommonRoad の試作の場所
  - 2026-12-08 人間の判断で A（CARLA の地図 API を正）。オフラインまで済み: `src/adenv/traffic/`（停止領域・速度制限で計画の時間を付け直す。numpy だけ）、`nusc_stop_areas.py`（nuScenes の stop_line を計画の座標に）、`traffic_rollout.py`（制約なし・ありの追従比較）、`make traffic-areas` / `traffic-rollout`。mini の信号 5 場面（止まれるのは 3）で、制約ありは止まれる場面の違反 0、停止位置の誤差 LQR 0.34 m・acados 0.23 m（docs/baseline.md の C4）
  - （旧）次: 閉ループ。CARLA の provider（`TrafficLight.get_stop_waypoints`・状態、停止標識の landmark、速度標識）→ TrajectoryTracker で計画を制約してから追従器に渡す → Bench2Drive の RunningStopTest / RunningRedLightTest で制約なし・ありを比べる。dev10 は信号・停止標識の違反が少ない（A6 の pid で停止標識 1、赤信号 0）ので、停止線のあるルートの選び方を決める必要がある
  - 2026-12-08 人間の指示で、閉ループのルート一覧と交通規則は Lanelet2 で（docs/c4_traffic_rules.md の「閉ループは Lanelet2 で」）。Lanelet2 は submodule にせず `external/lock.json` に固定（タグ 1.2.3、コミット ae39c8d673264afac2339c4f0252df53a7ba82dd、cp38 wheel の sha256 も記録）、`make lanelet2-fetch`。CARLA の OpenDRIVE から全 12 町の Lanelet2 地図（`make lanelet2-maps`、サーバ・GPU 不要）、Bench2Drive-220 の解析とルート一覧 `closedloop/routes/stopline10.txt`（停止標識 5・信号 5。`make lanelet2-routes`）、閉ループの provider `closedloop/team_code/lanelet2_traffic.py`（`B2D_TRAFFIC=lanelet2`、既定 off）、`make lanelet2-test`（66 件）
  - 次: 閉ループの比較（GPU、数時間）。`make b2d-eval ALGO=uniad_tiny CONTROLLER=<pid|lqr|acados> ROUTES=stopline10 TRAFFIC=<off|lanelet2>` の 6 run で、RunningStopTest / RunningRedLightTest の違反数と停止位置の誤差、`traffic.geom_offsets_m`（地図の線と actor の位置のずれ）を表にする。**実行前に人間の了承を得る**
  - 2026-12-08 人間の了承あり。実行中: `logs/agent/c4_stopline10.sh`（uniad_tiny × pid/lqr/acados × TRAFFIC off/lanelet2、stopline10、B2D_IMAGE=b2dzoo-acados:latest、TAG=uniad_tiny_<ctrl>_stopline10_<off|l2>_c4）開始 23:01
  - 2026-12-09 02:03 ホスト再起動後に再開。実行中: logs/agent/c4_stopline10.sh
  - 2026-12-10 00:51 6 本終了。acados × lanelet2 は CARLA の segfault のあと CUDA OOM で 8/10 ルートが Agent crashed。実行中: logs/agent/c4_acados_l2_r2.sh（TAG=uniad_tiny_acados_stopline10_l2_c4r2）開始 00:51
  - 2026-12-10 6 本終了（acados × lanelet2 は c4r2 で 10/10）。結果は docs/baseline.md の「C4 閉ループの比較」。制約ありは停止標識違反が減る（pid・acados 4 → 1）一方で完走率が下がる（pid 61.6 → 42.2）。原因は出発地点の停止線で止めることと、止まった uniad_tiny が再発進しないこと
  - 質問: 次の対処はどれにしますか。(a) 出発時に既に停止領域内・直前にいる線は無視する（評価のやり方は変えない） (b) 停止を解いた後に計画が止まったままなら補う（プランナの出力の上書き） (c) 両方
  - 2026-12-10 人間の判断で (a)。`lanelet2_traffic.py` に B2D_TRAFFIC_START_IGNORE（既定 10 m、0 で無効）: ルートの最初の tick で自車から 10 m 以内の停止線はそのルートの間ずっと無視。stopline10 で出発時に掛かっていた線は 4.2〜7.7 m（停止点 + 余裕）なので全部入る。`make lanelet2-test` 67 件。実行中: pid × lanelet2（TAG=uniad_tiny_pid_stopline10_l2s_c4）開始 17:06
  - 2026-12-10 人間の指示: pid が良ければ lqr・acados も回して表を差し替える。`logs/agent/c4_l2s_chain.sh`（pid の run の終了を待ち、DS > 11.3 かつ RC > 42.2 なら lqr → acados → b2d-compare）を実行中
  - 2026-12-10 pid（START_IGNORE）: DS 48.9・RC 79.9（制約なし 33.1・61.6）で GOOD、lqr を開始。21:30 ごろホストが固まり 21:48 に再起動（lqr は 5/10 記録、原因不明。カーネルログに OOM・Xid なし）。`logs/agent/c4_l2s_resume.sh`（RESUME で lqr の残り → acados → b2d-compare）で再開、メモリと GPU を logs/agent/c4_mem.log に 1 分ごと記録
  - 2026-12-10 再開直後に Town13 のルート 3876 で CUDA OOM（CARLA 9.4 GB + デスクトップ 1.35 GB）。人間がアプリを閉じて GPU 555 MiB・RAM 空き 27 GB にしたうえで、`logs/agent/c4_l2s_r2.sh`（lqr を TAG=…_l2s_c4r2 で最初から → acados → b2d-compare）を実行中 22:00
  - 2026-12-11 06:02 9 run 終了。結果は docs/baseline.md の「C4 閉ループの比較」。pid は START_IGNORE で DS 48.9・RC 79.9（制約なし 33.1・61.6、START_IGNORE なし 11.3・42.2）。lqr・acados はどの設定でも DS 2〜7（追従器側の問題、C3a が先）。出発地点の停止標識は制約なしでも違反になるので、START_IGNORE は信号だけにするのが次の候補
  - 2026-12-11 人間の指示で、出発地点の停止標識の扱いを直す（ブランチ agent/C4-start-stopsign）。START_IGNORE は信号だけ（そのルートの間ずっと無視）、停止標識は自車が出発点から B2D_TRAFFIC_START_DEFER（既定 2 m）動くまで保留し、そのあとは普通の停止標識。あわせて停止標識の「止まった」とみなす範囲を線から B2D_TRAFFIC_STOP_NEAR（actor 幾何で既定 3.5 m、lanelet2 幾何は従来の 6 m）に狭めた（6 m だと出発点で立っているだけで停止済みになり、RunningStopTest の 4 m に入らない）。テスト 3 件、`make lanelet2-test` 70 件。確認の run（pid × lanelet2、stopline10、約 3.5 h）は C3a の run と GPU の順番を決めてから
  - 2026-12-11 確認の run（pid × lanelet2、停止標識を保留、TAG=uniad_tiny_pid_stopline10_l2d_c4）: DS 38.6・RC 62.5（START_IGNORE 版 48.9・79.9）。停止標識違反は 4 → 1（3904・3905 は違反なしで DS 100 に）。一方で 2416 は 80 → 5、3189 は 80 → 13、27529 は停止標識で 3136 tick 止まったまま。止まったあと uniad_tiny が再発進しない件（原因 2）が停止標識で出ている
  - 2026-12-15 人間の指示で再発進の対処（ブランチ agent/C4-restart、047d2f8）。止まり方はルートで違った: 27529 は B2D の PID が「計画の速度 < 0.4 m/s でブレーキ」のため停止点の 1.6 m 手前（線から 3.6 m）で止まり、ラッチの 3.5 m に入らず制約が解けない（RunningStopTest は 4 m で停止とみなし違反なし）。2416 は解けたあと uniad_tiny の計画が全部 0 のまま。3189 は停止標識の制約が一度も効いておらず別件。対処: ラッチ半径の既定を actor 幾何で 3.9 m に、B2D_TRAFFIC_RESTART=1 で停止標識が解けたあと計画が 1 m 未満なら Lanelet2 の中心線（分岐はルートの目標点に近いほう）を 2 m/s で進む計画に差し替える（解けた地点から 10 m・20 s まで、信号などの制約はそのまま）。テスト 3 件、`make lanelet2-test` 80 件
  - 2026-12-15 22:56 確認の run 終了（TAG=uniad_tiny_pid_stopline10_l2r_c4、10/10）: DS 55.3・RC 81.5、停止標識違反 0（保留だけの版 38.6・62.5・1、START_IGNORE 版 48.9・79.9・4）。2416 は 5 → 100（差し替え 7 ティック）、27529 は制約が解けて RC 28.7 → 64.3 だがその先で衝突。3189 の 12.9 → 100 は差し替えと無関係（ばらつき）で、停止標識違反 1 → 0 も 3189 の分なので変更の効果ではない。docs/baseline.md の「C4 停止標識のあとの再発進」
  - 次の候補: lqr・acados（目標点ゲートあり）でも TRAFFIC=lanelet2 + TRAFFIC_RESTART=1 を取り直す（各約 2.5 h）。3144（出発地点から動かない、制約なしでも同じ）は停止標識と関係ないので別件
  - 2026-12-16 人間の指示で記録の不足を埋める: ① stats() に restart_v・restart_dist・restart_s・restart_min_plan・start_defer・lookahead（39cb07a）② 切り分けの run ③ run_info.txt に B2D_TRACK_*・B2D_TRAFFIC* などの設定（run_closedloop.sh、③ を ② の前に入れた）
  - 2026-12-16 02:17 切り分けの run 終了（判定 3.9 m だけ、TAG=uniad_tiny_pid_stopline10_l2n39_c4、10/10）: DS 40.1・RC 66.8・停止標識違反 1。2416 は差し替えなしだと 5.4 のままで、再発進の効果を確認（5.4 → 100）。3.9 m の効果は確認できない（27529 は線の約 7.4 m 手前で計画が 0 になり制約が解けず RC 23.0）。残り: 停止標識の手前で止まってしまうと差し替えが始まらない
  - 2026-12-16 人間の指示で停止標識の手前で止まったときの補助を実装: B2D_TRAFFIC_APPROACH=1（make は TRAFFIC_APPROACH=1、既定 0）。有効な停止標識の手前（3.9〜15 m）で 1 s 以上止まり、計画が 1 m 未満なら、中心線に沿って 1 m/s で進む計画に差し替える（標識ごとに 20 s まで、停止の制約はそのまま、他の車・歩行者は見ない）。テスト 2 件、`make lanelet2-test` 82 件
  - 2026-12-16 比較の run（`logs/agent/c4_approach.sh`、TAG=uniad_tiny_pid_c4stop2_{r,ra}_*）は 2 本目の途中で中止（人間の指示。下の不具合のため。r_1 だけ完了、ra_1 の 27529 は途中まで）
  - 2026-12-16 図 `docs/figures/c4_stop_flow_27529.png`（`scripts/c4_plot_stop_flow.py`）を描いて見つけた問題: ① 補助の分岐の選び方が 27529 で誤り。ルートは右折だが補助は左へ進む（シミュレーション）。停止中にエージェントから渡る目標点が停止線の 2〜4 m 先しかなく、「終点が目標点に近い車線」では区別できない。次に曲がったあとのルートの点で選ぶ必要がある ② r_1 の 27529 は標識の 22.9 m 手前（出発直後）で計画が 0 になり RC 0。接近の補助の範囲 15 m の外なので、補助ありでも救えない ③ ra_1 の 27529 は補助が一度も働かず（approach 0 ティック）、uniad_tiny が自力で標識を越えた
  - 2026-12-16 修正: 補助の計画はリーダーボードの密なルート（約 1 m 間隔、`ADAgentMixin.set_global_plan` → `Lanelet2Traffic.set_route`）に沿う。ルートから 3 m より離れたときだけ従来の車線の中心線（分岐はルートに近いほう）。車線だけの方式は交差点の中で「いまの車線」が決まらず、分岐の選び方を直しても左へ進んだ。接近の補助の範囲は 15 → 25 m、上限は 20 → 30 s。テスト 1 件追加（Town01 の全分岐）、`make lanelet2-test` 83 件。残る制限: 再発進の補助は 10 m で終わるので、計画が 0 のままなら交差点の中で止まる
  - 2026-12-16 12:58 確認の run 終了（TAG=uniad_tiny_pid_c4stop2b_{r_1,r_2,r_3,ra_1,ra_2,ra_3b}。ra_3 は CUDA のメモリ不足で無効、ra_3b で回し直し）: 2416 は 6/6 本で DS 100。接近の補助は 27529 の 2 本で動作を確認（約 20 m 手前で止まったあと線まで進み、制約が解けて通過）。27529 の平均は r が DS 16.1・RC 92.4、ra が DS 22.3・RC 67.6 で、点数の改善は確認できない。残り: 標識のあとの右折での衝突と車線外れ（補助のない run でも起きる）。詳細は docs/baseline.md
  - 2026-12-16 18:14 lqr・acados の run 終了（ゲート + lanelet2 + 再発進、TAG=uniad_tiny_{lqr,acados}_stopline10_l2r_gate_c4、各 10/10）: lqr DS 35.0 → 50.8・RC 63.9 → 81.8、acados DS 37.9 → 39.0・RC 68.0 → 64.4、停止標識違反はどちらも 4 → 0。見つかった不具合: acados の 3905 は左折で対向車線に入り、対向車向けの停止標識で止まり続けた。詳細は docs/baseline.md
  - 2026-12-16 修正: 自車が車線と逆向きなら停止標識を対象外にする（RunningStopTest と同じ -0.17）。テスト 1 件追加、`make lanelet2-test` 84 件
  - 2026-12-16 20:15 確認の run 終了（acados、c4stop4、TAG=uniad_tiny_acados_c4stop4_l2r_gate、4/4）: 3905 は対向車線の標識で止まらなくなった（除外 55 ティック、RC 41.3 → 59.6）が、そのまま対向車線側で車 2 台と衝突して DS 41.3 → 18.1。停止標識違反 0。27529 は線の約 20 m 手前で計画が 0 になり RC 0（接近の補助は無効）。残り: acados が左折で内側に入り対向車線に乗る（C9）。詳細は docs/baseline.md
  - 2026-12-08 23:02 中断（未実行）: コンテナを起動できない。ホストの NVIDIA ドライバが 580.178.04 → 580.196.07 に自動更新され、読み込まれているカーネルモジュール（580.178.04）と食い違っている（`Driver/library version mismatch`）。ホストの再起動が要る。再起動後に `logs/agent/c4_stopline10.sh` をそのまま流せばよい（worktree から動かすので `COMPOSE_PROJECT_NAME=adenv` で既存の b2d-zoo / b2d-hydranext を作り直す）

- [ ] C5 BEVFormer の TensorRT 化
  - 前提: B1, C1
  - 内容: DerryHub/BEVFormer_tensorrt を別コンテナで動かし、RPC で UniAD/VAD 側から呼ぶ（同じプロセス内での差し替えはしない）
  - 完了条件: mini での開ループ指標が `docs/baseline.md` の許容差に収まる。レイテンシ（p50/p99、ウォームアップ後）と VRAM を元の実装と比較
  - 懸念: FP16/INT8 での精度の劣化。TensorRT・ドライバ・イメージの版を必ず記録する

- [ ] C6 長時間の車載動画での評価パイプライン
  - 前提: C1
  - 内容: 単眼の正面映像 → 3DGS で他視点を合成して nuScenes 形式に揃える → SLAM で自車の軌道と速度を推定 → モデル出力と SLAM 軌道のずれ → 規則ベースの検査 → 失敗候補シーンの一覧
  - 完了条件: 短い動画（数分）で一覧が出る。SLAM と 3DGS の誤差の見積もりを `docs/long_video_eval.md` に書く
  - 懸念: SLAM と 3DGS の誤差が、検出したい失敗より大きくなりうる。方式（SLAM の種類、3DGS の手法）は着手前に人間が決める（**着手前に止まる**）

- [ ] C7 WorldEngine の RL 後学習
  - 前提: RL で fine-tune した重みの公開（外部要因）
  - 内容: AlgEngine の経路で後学習と評価
  - 完了条件: 重みが公開されるまでは `[!]` のまま。公開されたら、起動確認と 1 エピソードの rollout まで
  - 懸念: Ray と評価が同じ GPU を取り合う

- [ ] C8 VLM からの危険判断 NN の蒸留
  - 前提: C6
  - 内容: VLM の判断を教師にして、危険判断用の NN を UniAD 上に蒸留する。入力は nuScenes 形式と正面 1 カメラ形式の両方に対応
  - 完了条件: 教師データの作り方と評価指標を `docs/vlm_distill.md` に書き、人間が承認してから実装（**設計の段階で止まる**）
  - 懸念: 教師データ作りの負担が大きい。VLM の判断の誤りがそのまま教師になる

- [ ] C9 acados の DS が低い原因の調査（重みの調整で lqr は直ったが acados は直らない）
  - 前提: C3a
  - 背景（2026-12-11、uniad_tiny、TRAFFIC=off）: 操舵の重みを上げると lqr は c3a4（4 ルート）で DS 4.2 → 41.9（Q=1,1,1,1 R=0.1,100）。acados は W=1,1,0.5,2,0.1,50 で完走率は 25 → 60 に上がったが DS は 5.2 → 5.3 のまま（完走しても構造物・車との衝突、車線逸脱、停止標識無視が残る）。目標点ゲートを入れると stopline10 で acados 37.9（lqr 35.0、pid 33.1）なので、計画がルートから外れたときの操舵以外にも acados 固有の要因がありそう
  - 内容: 開ループの代用指標（`scripts/c3a_replay.py`）と閉ループの軌跡（`scripts/c3a_plot_divergence.py`、`scripts/c3a_tracker_gap.py`）で lqr と acados の違いを切り分ける。候補: (1) 時間格子（acados は dt 0.1 s × N 20 = 2 s、計画は 3 s）と参照の補間、(2) 操舵の状態として渡す `_prev_steer`（レート制限後の値）と MPC 内の steer_rate、(3) SQP_RTI 1 反復での解の質（反復回数を増やす）、(4) `cost_set` で実行時に変えた重みが効いているか（重みを変えた解の差を単体テストで確認）、(5) 縦方向（pid のまま）との相互作用
  - 完了条件: 原因と直し方を docs/baseline.md に書き、c3a4 で acados の DS が調整後の lqr と同程度（40 前後）になるか、ならない理由が説明できる
  - 懸念: 閉ループ 1 本（c3a4）が約 1.5 h、stopline10 が約 4 h。同じ設定でも DS は揺れる。run の数は着手前に人間と決める（**run の計画を書いて止まる**）
