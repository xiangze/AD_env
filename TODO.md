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
  - 質問（新しい項目にするか）: 追従器（lqr・acados）が pid より DS で 25〜30 低い原因の切り分け（低速しきい値・PID との切り替え・参照の作り方）。C3 の完了条件の範囲外
  - 前提: A6, B4
  - 内容: `B2D_CONTROLLER=acados` を検証・調整する（横方向は MPC、縦方向は既定どおり PID）。solve 失敗時は LQR に切り替える fallback と、その回数のログ
  - 完了条件: dev10 で pid / lqr / acados の 3 通りの DS・SR・solve 時間（p50/p99）を記録。20 Hz（50 ms）の制御周期に p99 が収まる
  - 懸念: solve 時間が周期を超える。fallback が多発すると acados の評価になっていない（fallback 率も記録する）

- [ ] C4 交通制約の注入
  - 前提: C3
  - 内容: Lanelet2 の地図 → behavior_velocity 相当の処理（停止線・信号・速度制限）→ NMPC の制約（速度上限・停止位置）。まずオフライン追従（`run_cosim.py`）で試し、次に閉ループへ
  - 完了条件: 停止線のあるシナリオで、制約あり・なしの停止位置誤差と違反回数を比較した表
  - 懸念: 範囲が大きい。CommonRoad の試作と二重管理にならないよう、どちらを正とするかを着手前に人間に確認する（**着手前に止まる**）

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

- [ ] C6-DF1 `failures.jsonl` スキーマ拡張（DriveFoundry 由来）
  - 前提: C1（runs/ 契約が master に入っていること）
  - 内容: 既存フィールドを維持したまま、オプションフィールド `scene_factors`・`outcome_eval`・`counterfactual_note` を追加する
    ```jsonc
    // 追加フィールド（省略可、後方互換）
    "scene_factors": {"traffic_density": "high", "curvature_rad_m": 0.08, "weather": "clear"},
    "outcome_eval":  {"collision": false, "off_road": false, "pdms": 0.61},
    "counterfactual_note": ""   // 人間 or VLM が後で埋める
    ```
  - 手順: `tools/runs/runlib.py` の `write_failure()` にオプション引数を追加 → `smoke` テストのフィクスチャを更新して L0 CI（`make check`）が通ることを確認
  - 完了条件: `make check` が通る。既存の `failures.jsonl` を読む `compare` / `report` が壊れない
  - なぜ今か: C6 の失敗候補に因果的な文脈を付けておくと C7・C8 の教師信号になる。F4（報酬差し替え）の前に済ませると蒸留の質が上がる

- [ ] C6-DF2 `report` コマンドに VLM アノテーション呼び出しを追加（DriveFoundry 由来）
  - 前提: C6-DF1
  - 内容: `--annotate-with-vlm` フラグを追加。`reliable=true` の失敗候補を Qwen2.5-VL に渡し、`scene_factors.risk_reason`（1〜2 文）を生成して `failures.jsonl` に書き戻す
    ```
    python tools/runs/report.py runs/<id> --annotate-with-vlm
    ```
  - 手順: `tools/runs/report.py` にフラグとループを実装 → `make video-eval-demo` が通ることを確認 → nuScenes-mini の 1 シーンで試験実行
  - 完了条件: nuScenes-mini の 1 失敗候補に `risk_reason` が付いた `failures.jsonl` が出力される
  - 懸念: Qwen2.5-VL のコンテナ / API エンドポイントが必要。着手前に利用可能かを確認する

- [ ] C6-DF3 失敗候補リストに「稀さスコア」を追加（DriveFoundry 由来）
  - 前提: C6-DF1
  - 内容: S7 ヒステリシス候補化の出力に `rarity_score`（float）を追加。CLIP または ResNet で前方フレームを埋め込み → MiniBatchKMeans → クラスタ中心距離をソフトマックスで正規化
  - 手順: S7 出力に `rarity_score` フィールドを追加 → `compare` / `report` のソート基準にオプション `--sort-by rarity` を追加 → `make video-eval-demo` が通ることを確認
  - 完了条件: `make video-eval-demo` が通り、`failures.jsonl` に `rarity_score` フィールドが出る
  - なぜ: CARLA / WorldEngine での再シミュレーション対象の優先度付けに使える（WorldEngine のレアケース抽出と同じ思想）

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
