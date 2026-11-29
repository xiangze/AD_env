# AGENTS.md — AD_env で作業するエージェント（と人間）へ

このファイルは Coding agent が最初に読む作業規約。人間向けの導入手順は `README*.md`、
環境構築の落とし穴は `environment-and-build.md`、閉ループは `README_b2dzoo.md`、評価結果の契約は `runs/README.md`。

## 1. このリポジトリは何か

E2E 自動運転モデル（UniAD / VAD / Hydra-NeXt / SparseDrive ほか）と古典制御（PID / LQR / acados NMPC）を組み合わせ、
**開ループ（nuScenes）・閉ループ（Bench2Drive / CARLA）・車載動画・3DGS シミュレーション（WorldEngine）**で
同じ物差しで評価するための環境。モデル本体はすべて上流の submodule で、このリポジトリの価値は
**統合（Dockerfile / compose / Makefile）、制御の差し替え（`closedloop/`, `e2e_mpc_bridge/`）、評価の契約（`runs/`, `tools/runs/`）**にある。

主目標は Plan B: E2E プランナの軌道を MPC が追従するハイブリッド構成。

## 2. 地図

| パス | 中身 | 編集してよいか |
|---|---|---|
| `UniAD/ VAD/ SparseDrive*/ Bench2Drive*/ Hydra-NeXt/ WorldEngine/ DriveArena/ BEVFormer/ acados/` | 上流 submodule | **不可**（下記「パッチ方式」） |
| `closedloop/team_code/` | CARLA エージェント（トラッカ差し替え） | 可 |
| `closedloop/tests/` | トラッカの単体・運動学テスト | 可 |
| `e2e_mpc_bridge/` | E2E 出力 → MPC の契約（`mpc/contract.py`）と acados MPC | 可 |
| `docker/b2dzoo/` | b2dzoo イメージの環境定義・**上流へのパッチ**・評価ツール | 可（イメージ再ビルドが要る） |
| `tools/runs/` | runs/ 契約の実装（標準ライブラリのみ） | 可 |
| `video_eval/` | 長時間車載動画の失敗抽出（SLAM → [3DGS] → 推論 → 規則 → 候補）。誤差予算は `video_eval/README.md` | 可 |
| `runs/` | 評価結果。`runs/baselines/` だけ git 管理 | baselines は人間の承認後のみ |
| `Dockerfile.*`, `compose.*.yml`, `Makefile*` | ビルドと運用 | 可（下記の注意） |
| `AlpaMayo/{mock,real,GCP}` | VLA の推論（mock は GPU なしで動く） | 可 |

## 3. 守ること（MUST / MUST NOT）

1. **submodule の中を直接編集しない。** 上流の修正はビルド時に当てるパッチにする
   （例: `docker/b2dzoo/patches/patch_leaderboard.py`）。submodule の SHA を動かすときは理由をコミットメッセージに書く。
2. **重い処理を勝手に始めない。** 次は人間に確認してから:
   イメージの再ビルド（mmcv の CUDA ops で約 1 時間）、`ROUTES=220`（数日）、学習・強化学習、
   データセットのダウンロード（数百 GB）、`runs/baselines/` の更新、Artifact Registry への push。
3. **データ・重み・run を git に入れない。** `data/`, `*.pth`, `runs/<run_id>/` は対象外。
4. **評価の成否はログではなく JSON で判断する。** `runs/<id>/metrics.json` と `compare.json`、
   コマンドの終了コード（下記）を見る。「動いたように見える」で完了にしない。
5. **秘密情報を書かない。** `.env`、HF_TOKEN、WANDB_API_KEY、GCP の鍵をログ・manifest・コミットに出さない
   （`runlib` は名前に TOKEN/KEY/SECRET を含む環境変数を manifest から除外する）。
6. **環境前提を崩さない。** 単一 GPU（RTX 3080 Ti 12GB, sm_86）想定。CARLA の UE4 は非 root でしか起動しない。
   b2dzoo イメージは 2 つのコードツリー（`b2dzoo` と `hydranext`）を `ZOO_ROOT` で切り替える。詳細は `README_b2dzoo.md`。
7. 既存の Makefile 警告（`eval-vad`, `eval-closedloop` の recipe 上書き）は既知。新しいターゲット名は衝突させない。

## 4. 実行の階層（速いものから順に回す）

| 段 | コマンド | 必要なもの | 目安 | いつ |
|---|---|---|---|---|
| L0 | `make check` | Python 3.8+ のみ | 数秒 | 変更のたび。CI でも必須 |
| L0 | `make smoke` | Python 3.8+ のみ | 数秒 | `tools/runs/` や契約を触ったとき |
| L0 | `make video-eval-demo` | Python 3.8+ と numpy | 数秒 | `video_eval/` を触ったとき |
| L0 | `make b2d-test` | b2dzoo コンテナ（GPU・CARLA 不要） | 1 分 | `closedloop/` や `e2e_mpc_bridge/` を触ったとき |
| L1 | `make smoke-gpu ALGO=uniad_tiny CONTROLLER=lqr` | GPU + CARLA + 重み | 10〜20 分 | 閉ループ経路を触ったとき |
| L2 | `make run-b2d ALGO=vad CONTROLLER=lqr`（dev10） | 同上 | 1〜2 時間 | 比較実験。人間の指示があるとき |
| L2 | `make run-b2d-matrix ALGOS="uniad_tiny vad hydranext" CONTROLLERS="pid lqr"` | 同上 | 半日 | 同上 |
| L3 | `make run-b2d ROUTES=220` / Vertex AI | 同上 / GCP | 数日 | 人間の明示的な指示があるときだけ |

GPU や CARLA がない環境では L0 までで止め、「L1 以降は未実施」と報告する。

## 5. 評価の標準フロー（runs/ 契約）

どの評価も `runs/<run_id>/` に `manifest.json`・`metrics.json`・`failures.jsonl` を書く（仕様は `runs/README.md`）。

```bash
make run-b2d ALGO=vad CONTROLLER=lqr        # 評価 → runs/ へ取り込み → compare → report.html
make runs-compare                           # 最新の run をベースラインと比較
make runs-table                             # 全 run を Markdown 表に
```

終了コード（スクリプトはこれを守る。新しいツールも同じ規約にする）:

| コード | `tools.runs.compare` | `make run-b2d` |
|---|---|---|
| 0 | 合格 | 評価成功 かつ 合格（またはベースライン未作成） |
| 1 | 回帰（許容幅を超えて悪化） | 回帰 |
| 2 | 入力不正（必須指標の欠落、run が契約違反） | 取り込み失敗 |
| 3 | ベースラインなし | — |
| その他 | — | 評価自体の終了コード（評価失敗を優先して返す） |

新しい評価（車載動画、nuScenes 開ループ、WorldEngine の SimEngine など）を追加するときは、
評価スクリプトの最後で `python3 -m tools.runs.runlib new / metrics / failure / finalize` を呼ぶ
（`runs/README.md` の例）。指標名は `runs/README.md` の標準名から選び、許容幅を `runs/baselines/thresholds.json` に足す。

## 6. 完了の定義

作業を「完了」と報告してよいのは、次をすべて満たすとき:

1. `make check` が通る（新しいコードには `tests/` か `closedloop/tests/` にテストを足す）。
2. 触った層に対応する段（第 4 節）まで実行した。実行できなかった段は理由とともに明記した。
3. 評価を伴う変更では、run のパスと `compare.md` の結論（合格・回帰・ベースラインなし）を報告した。
   回帰があれば、許容幅を広げて通すのではなく、原因の仮説を書いて人間の判断を仰ぐ。
4. Dockerfile や依存を変えたら `environment-and-build.md` の該当箇所を更新した。

## 7. よくある作業のレシピ

- **制御器を足す**: `closedloop/team_code/trajectory_tracker.py` に実装 → `closedloop/tests/test_tracker.py` に運動学テスト
  → `run_closedloop.sh` の `B2D_CONTROLLER` 分岐と `tools/runs/ingest_b2d.py` の `CONTROLLERS` に名前を足す
  → `make b2d-test` → `make smoke-gpu CONTROLLER=<new>`。
- **プランナを足す**: `closedloop/team_code/ad_<name>_agent.py`（`ad_agent_base.py` を継承）→ `run_closedloop.sh` の `case`
  → `Makefile.runs` の `B2D_CKPT_FILE` → `make smoke-gpu ALGO=<name>`。
- **指標を足す**: 生成側で `metrics.json` に snake_case で書く → `runs/README.md` の表 → 必要なら `thresholds.json`。
- **ベースラインを更新する**: 人間の承認後に `make runs-promote RUN=runs/<id>` → `git add runs/baselines/`。
- **上流のバグを直す**: `docker/b2dzoo/patches/` にパッチスクリプトを足し、Dockerfile から適用する。

## 8. 迷ったら聞くこと

- 不可逆・高コストの操作（第 3 節 2）。
- 評価指標の定義や許容幅を変えるとき（結果の比較可能性が壊れる）。
- 開ループと閉ループで結論が食い違うとき（どちらを信じるかは研究上の判断）。
