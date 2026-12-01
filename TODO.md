# TODO（エージェントは上から順に 1 項目ずつ）

状態: `[ ]` 未着手 / `[~]` 作業中 / `[x]` 完了（完了条件を確認済み） / `[!]` 止まっている（理由を書く）

## Phase A: 動作確認（基準値を取る）
- [x] A1 環境の事前確認 — 完了条件: `make gpu-status` とビルド済みイメージの環境確認（torch/CUDA/numpy/主要ライブラリ）を `docs/baseline.md` に記録
  - 2026-12-01 人間の判断で完了条件を変更（元は「各コンテナの `verify_env.py`」。b2dzoo / sparsedrivev2 は未ビルドのため、ビルド後に実行する）
- [x] A2 UniAD mini 開ループ — `make eval-mini` / 完了条件: L2・衝突率・コミットハッシュを `docs/baseline.md` に記録
  - prepare-mini を飛ばして `make up-uniad2 eval-uniad-openloop` で実行。`prepare_mini_data.sh` にデータを移動しかけるバグあり（baseline.md の A2 を参照）
- [!] A3 VAD mini 開ループ — `make eval-vad` / 完了条件: A2 と同じ形式で記録（mini infos が作れなければ `[!]`）
  - 止まっている理由（2026-12-01）:
    1. VAD のチェックポイントがない。`/mnt/ckpts/vad/` が空で、`VAD_base.pth` はホストのどこにも見つからない。チェックポイントは読み取り専用の決まりなので、エージェントはダウンロードしない。
    2. 評価が書き出す `data/infos/nuscenes_map_anns_val.json`（= `/mnt/data/infos/vad/`）がまだなく、そのディレクトリは root 所有で書き込めない。
  - mini infos はある: `/mnt/data/infos/vad/vad_nuscenes_infos_temporal_val.pkl` は v1.0-mini、81 サンプル。
  - 質問: `VAD_base.pth` を `/mnt/ckpts/vad/` に置いて、`/mnt/data/infos/vad/` を書き込めるようにしてもらえるか（または map anns json の書き先を別にするか）。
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
- [ ] A6 CARLA 閉ループのスモーク（dev10, pid / lqr）
- [ ] C1 全系統の指標を 1 つの表に集約
- [ ] C2 UniAD/VAD の追従後再採点
- [ ] C3 閉ループでの acados 本格対応
