# runs/ — 評価 1 回 = 1 ディレクトリの契約

開ループ（nuScenes）、閉ループ（Bench2Drive / CARLA）、車載動画、3DGS シミュレーション（WorldEngine など）のどの評価も、
同じ形のディレクトリに結果を書く。人間・CI・Coding agent は **ログではなく `metrics.json` と `compare.json` を読む**。

```
runs/
├── README.md                 この文書（git 管理）
├── baselines/                git 管理。小さい JSON だけ
│   ├── thresholds.json       指標ごとの「良い向き」と許容幅
│   └── <key>.json            ベースライン（compare --promote で作る）
└── <run_id>/                 git 管理外（runs/.gitignore）
    ├── manifest.json         再現情報: git + submodule SHA、イメージ digest、重みの指紋、設定、seed、GPU、コマンド
    ├── metrics.json          共通スキーマの指標（下記）
    ├── failures.jsonl        失敗イベント 1 行 1 件
    ├── compare.md / .json    ベースラインとの差分と合否（tools.runs.compare）
    ├── report.html           1 ページの可視化（tools.runs.report）
    ├── artifacts/            図・動画クリップ（大きい動画は symlink）
    └── raw/                  上流ツールの出力そのまま（summary.json, result.json, logs → symlink）
```

- `run_id` = `<UTC時刻>_<planner>_<controller>_<benchmark>_<git短縮SHA>[-dirty]`
- ベースラインのキー = `<benchmark>__<planner>__<controller>`（`/` は `-`）。例: `bench2drive-dev10__vad__lqr.json`
- 書き込みはすべてアトミック（`.tmp` → rename）。途中で落ちた run は `status=running` のまま残り、`validate` で弾かれる。

## metrics.json（schema_version 1）

```json
{
  "schema_version": 1,
  "run_id": "20261129-013000_vad_lqr_bench2drive-dev10_96e9fa3",
  "mode": "closed_loop",
  "benchmark": "bench2drive/dev10",
  "planner": "vad",
  "controller": "lqr",
  "status": "ok",
  "metrics": {"driving_score": 41.2, "success_rate": 20.0, "collisions": 3},
  "counts":  {"n_routes": 10, "n_recorded": 10},
  "extra":   {}
}
```

| フィールド | 規則 |
|---|---|
| `mode` | `closed_loop` / `open_loop` / `video` / `sim` |
| `status` | `ok`（全件完了）/ `partial`（欠損・クラッシュあり）/ `failed` / `running`（未確定） |
| `metrics` | **snake_case の名前 → 数値か null だけ**。表や文字列は `extra` へ |

### 標準の指標名（新しい評価を足すときはまずここから選ぶ）

| mode | 指標 | 良い向き |
|---|---|---|
| closed_loop | `driving_score`, `success_rate`[%], `driving_efficiency`, `driving_smoothness` | 高 |
| closed_loop | `collisions`, `collisions_{vehicle,pedestrian,layout}`, `red_light`, `off_lane`, `route_dev`, `timeouts` | 低 |
| open_loop | `l2_1s`, `l2_2s`, `l2_3s`, `l2_avg`, `col_1s`, `col_2s`, `col_3s`, `col_avg` | 低 |
| open_loop | `pdms`, `epdms`（NAVSIM 系） | 高 |
| video | `ego_deviation_l2_mean`（疑似正解の自車軌跡との差）, `plan_jitter_mean`（連続フレーム間の計画の揺れ）, `n_failures` | 低 |
| video | `infer_fps`, `coverage`（推論できたフレームの割合） | 高 |
| sim | `success_rate`, `pdms`, `ego_progress` | 高 |

許容幅は `baselines/thresholds.json` の `by_mode.<mode>.<metric>` に書く。

## failures.jsonl

```json
{"id": 0, "kind": "collision_vehicle", "severity": 0.4, "t": null, "frame": null,
 "ref": {"route_id": "1711", "save_name": "..."}, "clip": null, "note": "Agent collided against ..."}
```

- `kind` は snake_case。閉ループでは leaderboard の違反種別から変換する（`tools/runs/ingest_b2d.py` の `INFRACTIONS`）。
- 動画評価では `plan_deviation`, `plan_jitter`, `low_confidence`, `perception_dropout` などを使う。
- `severity` は 0〜1。閉ループでは 1 −（Bench2Drive のペナルティ係数）、ルート終了とクラッシュは 1.0。
- `clip` は run からの相対パス。存在しないパスは `validate` で弾かれる。

## よく使うコマンド

```bash
make check                                   # L0: このツール群の単体テスト（CPU, 数秒）
make smoke                                   # L0.5: fixture で ingest → validate → compare → report（CPU）
make run-b2d ALGO=vad CONTROLLER=lqr          # 閉ループ評価 → runs/ へ取り込み → compare → report
make runs-compare RUN=runs/<id>              # 合否（exit 0/1/2/3）
make runs-report  RUN=runs/<id>              # report.html
make runs-table                              # 全 run の指標を Markdown 表に
make runs-promote RUN=runs/<id>              # この run を新しいベースラインに（人間の承認後）
```

`compare` の終了コード: `0` 合格 / `1` 回帰 / `2` 入力不正（必須指標の欠落など）/ `3` ベースラインなし。

## 新しい評価（例: 単一の長時間車載動画）を runs/ に載せる

評価スクリプト側は 4 つの CLI を呼ぶだけでよい（Python から `Run` を直接使ってもよい）。

```bash
RUN=$(python3 -m tools.runs.runlib new --mode video --benchmark video/drive01 \
        --planner uniad2 --controller none --ckpt /mnt/ckpts/uniad/uniad_base_e2e.pth --seed 0)

python3 my_video_eval.py --out "$RUN/artifacts" ...        # 推論・疑似正解・クリップ書き出し
EC=$?

python3 -m tools.runs.runlib failure "$RUN" --kind plan_deviation --severity 0.8 \
        --t 1234.5 --frame 37035 --clip artifacts/clips/t1234.mp4 --note "左折で計画が対向車線へ"
python3 -m tools.runs.runlib metrics "$RUN" --from-json "$RUN/artifacts/video_metrics.json" \
        --set n_failures=$(wc -l < "$RUN/failures.jsonl")
python3 -m tools.runs.runlib finalize "$RUN" --exit-code $EC
python3 -m tools.runs.compare "$RUN" --allow-missing-baseline; python3 -m tools.runs.report "$RUN"
```
