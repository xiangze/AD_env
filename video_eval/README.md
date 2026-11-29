# video_eval — 単一の長時間車載動画からの失敗場面抽出

前方 1 台のカメラ動画しかない状況で、学習済みの E2E プランナ（UniAD / VAD / Hydra-NeXt）が
「人間の実際の運転と、パイプラインの誤差では説明できないほど食い違った場面」を探し、`runs/` に載せる。

```
動画 ─S0─▶ フレーム・内部パラメータ
     ─S1─▶ SLAM: T_world_cam（スケール不明）+ フレームごとの信頼度         stages.SlamBackend
     ─S2─▶ 計量スケール: OBD/GPS 速度で区間ごとに補正 → 取り付け位置で ego へ  stages.scale_from_speed → to_ego
     ─S3─▶ nuScenes 6 カメラの合成 + カメラごとの観測率(coverage)            stages.ViewSynth（3DGS / 空画像）
     ─S4─▶ プランナ推論（ego 状態は S2 の軌跡から）                           stages.Planner
     ─S5─▶ 計画 vs SLAM の「実際の未来」(ego 座標) のずれ、誤差予算で正規化     rules.evaluate
     ─S6─▶ 規則検査: deviation / jitter / kinematics / stop_mismatch          rules.py
     ─S7─▶ ヒステリシスで区間化 → 候補リスト → クリップ → runs/<id>/          candidates.py, pipeline.py
```

現状、S0〜S4 は **リプレイ用のアダプタ**（他所で作った TUM 軌跡や JSONL の計画を読む）と
未実装の雛形（`DroidSlamDocker`, `GaussianSplatSynth`, `UniADRpcPlanner`）のみ。S5〜S7 と誤差予算、
校正、runs/ 連携は動くコードで、合成データのテスト（`tests/video_eval/`）が通る。

```bash
make video-eval-demo                     # 合成ドライブ（故障 2 か所を注入）で S2/S5〜S7 → runs/ → report.html
python3 -m video_eval.pipeline --benchmark video/drive01 --planner uniad2 \
    --slam-tum slam.tum --slam-conf slam_conf.txt --speed-csv speed.csv --plans plans.jsonl \
    --budget budget.json --video drive01.mp4 --clips
python3 -m video_eval.calibrate --gt gt.tum --est ego_traj.tum --plans-real real.jsonl --plans-synth synth.jsonl --out budget.json
```

## SLAM と 3DGS の誤差をどう見積もるか

誤差は 3 層で扱う。**「見積もれない」を「正解のあるデータで測り、手元の動画では自己診断で上書きする」に分解する**のが方針。

### 層 1: 正解のあるデータで校正する（パイプラインの版ごとに 1 回）

`errors.ErrorBudget` は、計画の時間ごと(0.5〜3.0 s)・縦横別に 3 つの標準偏差を持つ:

| 項 | 何の誤差か | 測り方（`calibrate.py`） |
|---|---|---|
| `slam` | 「実際の未来」そのものの誤差（位置・スケール・向き） | nuScenes の CAM_FRONT だけで S1〜S2 を回し、GT の ego pose と **ego 座標での未来位置**を比較（`ego_future_errors`） |
| `synth` | 入力が合成であることによる計画の変化 | 同じサンプルで「本物の 6 カメラ＋本物の CAN」と「合成ビュー＋SLAM 由来の ego 状態」の計画の差 |
| `nominal` | 正常な運転でもモデルと人間はこれくらい違う | 本物の入力での計画と GT の未来の差（頑健な分散: 1.4826×MAD） |

`sigma_total(h)² = (sigma_slam/conf)² + sigma_synth² + sigma_nominal²`。z = ずれ / sigma_total が 3〜6 で
deviation のスコアが 0→1 に上がる。**校正前の既定値は仮の値**で、そのときの run は `status=partial` になる。

- 大域的な ATE ではなく **ego 座標での相対誤差**を使う。計画との比較に効くのは t0 の向きの誤差と局所スケールの誤差で、
  全体のドリフトは効かない。
- nuScenes は **シンガポールの場面を優先**する（日本と同じ左側通行）。CARLA / Bench2Drive は任意視点・任意天候の
  正解があるので、S3 と夜間・雨のストレステストに使う。
- **3DGS が本当に必要か自体を校正で決める。** `BlankViews`（前方だけ本物、他 5 台は黒）でも `synth` 項を測り、
  3DGS と大差なければ 3DGS を省く。前方だけの動画から後方カメラはほぼ観測されていない（追い越していく車も
  前方に見えている間しか写らない）ので、後方ビューの 3DGS は大きく外挿になる。
- カメラを 1 台ずつ空にして計画の変化を測る感度試験で、`stages.rig_coverage` の重みを決める。

### 層 2: 手元の動画での自己診断（フレームごと、`Trajectory.conf` と coverage に入れる）

- SLAM: バックエンドの重み・インライア比、ループ閉じ込みでの補正量、**2 つのバックエンド
  （DROID-SLAM と MASt3R-SLAM など）の不一致**、OBD/GPS 速度との局所スケール比（`scale_from_speed` が自動で conf を下げる）。
- 3DGS: 前方フレームを 10 枚に 1 枚学習から外して PSNR/LPIPS（観測された領域の品質）、
  レンダリングの累積不透明度 × 各画素を見た学習ビュー数（観測されていない領域の割合 = coverage）。
- frame_conf = min(SLAM conf, coverage)。`sigma_slam` は 1/conf で膨らみ、conf < 0.4 の候補は
  `reliable=false` として別枠にする（失敗ではなく「パイプラインが信用できない場面」）。

### 層 3: 人間のレビューで閾値を締める

上位の候補を人が見て「本当の失敗 / パイプラインの誤差 / 人間側の判断違い」をラベル付けし、
z の閾値と規則の重みを調整する。ラベル付きの集合は次の校正と回帰テストの固定データになる。

## 落とし穴（テストに入れてある）

1. **スケールを直してから取り付け位置を適用する。** ego に変換してからスケールを掛けると、
   1〜2 m のレバーアームが未スケールのまま混ざる（`test_slam_errors_and_budget`）。
2. UniAD / VAD の nuScenes での計画は **LiDAR 座標（x 右、y 前）**。`frame_convention: "nusc_lidar"` で読む。
3. nuScenes の開ループ評価の `command` は GT の未来から作られている。SLAM の未来から作っても同じリークになる。
4. 開ループのプランナは ego 状態に強く依存する（Is Ego Status All You Need?）。S2 の速度誤差は
   そのまま計画の縦方向のずれになるので、OBD か GPS の速度はほぼ必須。
5. 加速度・曲率は waypoint の差分ではなく 3 次の多項式フィットで評価する（差分は雑音を二重に微分して誤検出する）。

## 次の実装

- `DroidSlamDocker` / MASt3R-SLAM のコンテナと TUM＋信頼度の書き出し
- `export_nuscenes_mono` で nuScenes-mini のシンガポール場面から校正データを作る（関数は書いてあるが未検証）
- `UniADRpcPlanner`: nuScenes 形式のサンプル（画像パス、lidar2img、can_bus 18 次元）を組み立てて RPC 推論
- `GaussianSplatSynth`: 区間ごとの再構築、動的物体のマスク、coverage の出力
