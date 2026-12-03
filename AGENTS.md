# AD_env — エージェント向け作業指示（Claude Code / Codex 共通）

E2E 自動運転プランナ（UniAD / VAD / SparseDrive / Hydra-NeXt）と追従制御（acados / LQR / PID）を、
開ループ・NAVSIM・CARLA 閉ループで評価するための Docker 環境。全体像は `AD_env_evaluation_map.md` を読むこと。

## 作業の進め方
- 作業は `TODO.md` の上から順に 1 項目ずつ進める。項目ごとに `agent/<項目ID>-<短い名前>` ブランチを切り、1 項目 = 1 コミット以上。
- 各項目の「完了条件」をコマンドで確認してから `TODO.md` の状態を `[x]` にする。確認できなかったら `[!]` にして理由を書き、次へ進まない。
- 迷ったら推測で進めず、`TODO.md` の該当項目に「質問:」として書いて止まる。

## 絶対に守ること
- **サブモジュールは変更しない**: UniAD, VAD, sparsedrive, SparseDrive, SparseDriveV2, BEVFormer, WorldEngine, acados, DriveArena, Bench2Drive, Bench2DriveZoo, Hydra-NeXt。上流の挙動を変えたいときは、このリポジトリ側のパッチ（`docker/*/patches/`）か wrapper で行う。
- **データとチェックポイントは読み取り専用**: `${HOST_DATA_ROOT}`（既定 `/mnt/data`）、`${HOST_CKPT_DIR}`（既定 `/mnt/ckpts`）、`data/` 配下。削除・上書き・移動をしない。
- `docker system prune` / `docker volume rm` / `git push --force` / `git submodule update --remote` は実行しない。
- `.env` は読まない・書かない（`.env.example` を使う）。
- テストを通すためにアサーションを弱める、テストを skip する、golden ファイルを再生成することは禁止。golden を変える必要があるときは理由を書いて止まる。

## コードの約束
- コンテナ内で動くコード（`closedloop/`, `tools_cosim/`, `e2e_mpc_bridge/`, `run_cosim.py`, `*_tracker.py`, `uniad_vad_acados_mpc.py`）は **Python 3.8 互換・numpy 1.x 互換**。`match` 文、`list[int]` 形式の型ヒント、`X | Y` 型は使わない（`from __future__ import annotations` か `typing.List` を使う）。
- 座標系: 制御（MPC/LQR）側は ego 座標系 `X 前方, Y 左`（単位 m）。Bench2Drive の waypoints は `x 右, y 前方` なので `b2d_to_mpc` 経由で変換する。各プランナ（UniAD/VAD/SparseDrive）出力の座標系は変換関数の docstring に必ず明記する。
- `plan.npz` の形式: key `waypoints` = `(T_frames, M, 2)`、任意で `v`, `tokens`, `dt`。形式を変えるときは `docs/plan_npz_spec.md` を先に更新する。

## コマンド
| 目的 | コマンド | 所要 | GPU |
|---|---|---|---|
| 速いテスト（毎回） | `python -m pytest -q scripts/tests closedloop/tests` | 〜10 秒 | 不要 |
| compose の検証 | `make lint-compose`（なければ `docker compose -f docker-compose.yml -f compose.<x>.yml config -q`） | 〜10 秒 | 不要 |
| Makefile の dry-run | `make -n <target>` | 即時 | 不要 |
| GPU 状況 | `make gpu-status` | 即時 | — |
| 開ループ mini 評価 | `make eval-mini` | 数十分 | 要 |
| オフライン追従 | `make cosim-lqr` / `make cosim-vad-lqr` | 数分 | 不要 |
| CARLA 閉ループ | `make b2d-matrix` | 数時間 | 要（VRAM 12GB では厳しい） |

- GPU を使うターゲットは**同時に 1 つだけ**。開始前に `make gpu-status` を確認する。
- `docker build` と GPU 評価は時間がかかる。開始前に TODO.md に「実行中: <コマンド> <開始時刻>」を書き、ログは `logs/agent/` に保存して、要約だけを報告する。

## 完了の定義（全項目共通）
1. 速いテストが通る  2. 変更した compose/Makefile は `config -q` / `make -n` が通る
3. 動作確認の項目は、結果（指標・ログの場所・コミットハッシュ）を `docs/baseline.md` に追記してある
