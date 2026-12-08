# C4 交通制約: 地図と交通規則のライブラリの選び方

TODO.md の C4（停止線・信号・速度制限を NMPC の制約にする）の着手前の検討。**どれを正とするかは人間が決める**（TODO の約束）。
2026-12-08 時点の調査。

## 前提

- 完了条件は「停止線のあるシナリオで、制約あり・なしの停止位置誤差と違反回数を比較した表」。違反回数は Bench2Drive の
  `RunningStopTest` / `RunningRedLightTest` が数える。これらは **CARLA の地図（OpenDRIVE）と CARLA の信号・停止標識の actor** で判定する。
- 閉ループのコンテナ（b2dzoo）は **Python 3.8・numpy 1.20.0** 固定（AGENTS.md）。
- オフライン追従（`run_cosim.py`）のデータは nuScenes mini。nuScenes の地図は Lanelet2 でも OpenDRIVE でもない。
- TODO にある「CommonRoad の試作」は、このリポジトリにも隣のフォルダにも見当たらない（2026-12-08 に `commonroad` で検索。
  見つかったのは Autoware のソースだけ）。別の場所にあるなら教えてほしい。

## 候補

| | A. CARLA の地図 API（+ nuScenes の地図 API） | B. Lanelet2 | C. CommonRoad |
|---|---|---|---|
| 停止線の位置 | `TrafficLight.get_stop_waypoints()`、停止標識は `Map.get_all_landmarks_of_type` | 規制要素（RegulatoryElement）の停止線 | lanelet が停止線・信号・標識を参照する |
| 信号の状態 | 実行中の `TrafficLight.get_state()` | 地図には無い（実行時に別に与える） | 地図には無い（実行時に別に与える） |
| 速度制限 | 速度標識の landmark（値つき）、`Waypoint.get_landmarks` | `lanelet2_traffic_rules` の速度制限の問い合わせ（国ごとの規則） | 標識から |
| Python 3.8 | **入っている**（carla 0.9.15 のクライアント） | **wheel あり**（`lanelet2==1.2.1` cp38、b2dzoo で `pip download` を確認） | `commonroad-io` の最近の版は 3.9 以上で試験。2024.1 は 3.8〜3.12 |
| CARLA の町で使うには | そのまま | OpenDRIVE → Lanelet2 の変換が要る（commonroad-scenario-designer。3.8〜3.10 で試験） | OpenDRIVE → CommonRoad の変換が要る（同じツール） |
| 評価（Bench2Drive の違反判定）との一致 | **同じ地図・同じ actor** なので一致する | 変換で停止線・信号の対応がずれると、制約と判定が食い違う | 同左 |
| 実車・Autoware との近さ | 遠い（CARLA 専用） | **近い**（Autoware の地図形式。behavior_velocity_planner も Lanelet2 前提） | 研究用の形式 |
| nuScenes（オフライン） | nuScenes の地図 API の `stop_line`（種類: 信号・停止標識・横断歩道・譲れ・右左折）。**信号の色と速度制限は nuScenes に無い** | nuScenes 用の Lanelet2 地図は無い | nuScenes 用の CommonRoad 地図は公式には無い |
| 依存の重さ | 追加なし | lanelet2（C++ 拡張、boost） | commonroad-io + scenario-designer（変換に GUI 系の依存も入る） |

## 推奨: A を正にし、地図の取り出しを差し替えられる形にする

- 完了条件の違反回数は CARLA の地図と actor で判定される。制約も同じものから作れば、「制約を入れたのに判定で違反」が
  変換のずれではなく制御の問題だと言える。B・C は OpenDRIVE からの変換が挟まり、そのずれの切り分けが先に要る。
- 追加の依存が無く、Python 3.8 のまま入る。
- 地図の読み出しと制約の計算を分ける: `adenv/traffic/`（Python 3.8・numpy だけ）に
  「自車の参照軌道に沿った距離 s に対する速度上限 v_max(s) と停止位置 s_stop」を計算する部分を置き、
  地図からの取り出し（CARLA / nuScenes）は差し替えられる provider にする。後で実車や Autoware に寄せたくなったら、
  Lanelet2 の provider を足す（B を正にし直す必要はない）。
- behavior_velocity_planner は、隣の `Autoware/autoware.universe/planning/behavior_velocity_planner/` のうち
  停止線・信号・速度制限のモジュールの考え方（停止線の手前で止まる位置、黄信号の扱い）を参考にする。コードは持ち込まない。

## オフライン（run_cosim.py）での限界

nuScenes には信号の色の注釈が無く、地図に速度制限も無い。オフラインで試せるのは「停止線（停止標識・信号の線）で止まる」の
幾何だけで、信号は「赤と仮定」になる。信号の扱いと速度制限は閉ループ（CARLA）で確かめる。

## 決めてほしいこと

1. 正にするライブラリ: A（推奨）/ B（Lanelet2 を正。CARLA の町を変換して使う）/ C（CommonRoad を正）
2. TODO にある「CommonRoad の試作」が別の場所にあるなら、その場所（あれば C との関係を見直す）

## 出典

- Lanelet2（PyPI。1.2.1 は Python 3.8〜3.11 の Linux 版）: https://pypi.org/project/lanelet2/1.2.1/
- lanelet2_traffic_rules（速度制限・優先・通行可否）: https://docs.ros.org/en/jazzy/p/lanelet2_traffic_rules/
- commonroad-scenario-designer（OpenDRIVE → Lanelet2 / CommonRoad の変換。3.8〜3.10 で試験）: https://github.com/CommonRoad/commonroad-scenario-designer
- commonroad-io（PyPI）: https://pypi.org/project/commonroad-io/ 、2024.1: https://pypi.org/project/commonroad-io/2024.1
- CARLA の地図と landmark: https://carla.readthedocs.io/en/0.9.16/core_map/
- nuScenes の信号の色は記録されていない（nuScenes Knowledge Graph）: https://arxiv.org/pdf/2312.09676
- CARLA 0.9.15 の API は b2dzoo コンテナで確認（`Map.get_all_landmarks_of_type`、`TrafficLight.get_stop_waypoints`、`Waypoint.get_landmarks`）
