# C4 交通制約: 地図と交通規則のライブラリの選び方

TODO.md の C4（停止線・信号・速度制限を NMPC の制約にする）の着手前の検討。**どれを正とするかは人間が決める**（TODO の約束）。
2026-12-08 時点の調査。人間の判断: まず A（CARLA の地図 API）でオフラインまで、その後「閉ループのルート一覧と交通規則は Lanelet2 で」
（下の「2026-12-08 閉ループは Lanelet2 で」）。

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

## 2026-12-08 閉ループは Lanelet2 で（人間の指示）

人間の指示で、閉ループの **ルート一覧と交通規則を Lanelet2 で** 扱う。オフライン（nuScenes の stop_line）は従来どおり。
上の表の B の懸念（変換で停止線がずれる）は、変換を自前にして CARLA の OpenDRIVE と 1 対 1 に保ち、ずれを毎回記録することで扱う。

### 取得と版

- Lanelet2 は submodule にせず `external/lock.json` に固定する: タグ **1.2.3**、コミット **`ae39c8d673264afac2339c4f0252df53a7ba82dd`**、
  PyPI の wheel `lanelet2-1.2.3-cp38-cp38-manylinux_2_27_x86_64.whl`（sha256 `96e1cbfb…a21a`。PyPI の値と一致）。
  ライセンスは BSD-3-Clause（リポジトリの LICENSE を確認）。取得時の上流 master は `de0b1789fa2c8966815dd6f99eeb1d09825f0111`。
- `make lanelet2-fetch`（`scripts/fetch_external.sh`）がソースをそのコミットで `external/Lanelet2/` に置き、wheel を検証して
  `external/site/` に展開する。b2dzoo のコンテナは `external/` を読み取り専用で mount し、`external/site` を PYTHONPATH の最後に足す
  （イメージの作り直しは不要）。b2dzoo（Python 3.8・glibc 2.31）で import と全テストを確認。
- Python の `speedLimit` は km/h で返る（`lanelet2_map.speed_limit_mps` で m/s に直す）。`SpeedLimit` 規制要素
  （`de274-30`）は Germany の規則で効かなかったので、速度は lanelet の `speed_limit` 属性で持たせる。

### 地図: CARLA の OpenDRIVE → Lanelet2（`make lanelet2-maps`、サーバ・GPU 不要、全 12 町で約 40 秒）

`src/tools_cosim/carla_lanelet2_map.py` が CARLA 同梱の .xodr を `carla.Map(name, xodr)`（サーバ不要）で読み、
`src/adenv/traffic/lanelet2_map.py` が Lanelet2 の地図にする。出力は `external/lanelet2_maps/<Town>.osm` と `.json`
（CARLA の車線 (road, section, lane) → lanelet の対応、信号・停止標識の一覧、版の記録）。CARLA のアセットの条件が未確認なので、
地図はコミットしない（`docs/license.md` の CARLA の行）。

- 座標: x = CARLA の x、y = −CARLA の y（CARLA は左手系、Lanelet2 は右手系）。OSM は LocalCartesian（原点 0, 0）。往復の誤差 1 µm 未満
- lanelet: 走行車線 1 本につき 1 つ。区間のつなぎ目は端点を共有させ（中心線の端が 0.3 m 以内・向きが 60° 以内）、Lanelet2 の
  routing graph が CARLA の車線のつながりを `following` として持つ。隣の車線とは境界を共有しないので、車線変更の辺は無い
- 信号（landmark 1000001）: 有効な車線ごとに TrafficLight。停止線は OpenDRIVE の信号の (road, lane, s) の位置で車線を横切る線。
  `carla_signal_id` に OpenDRIVE の id（= 実行時の信号 actor の `get_opendrive_id()`）
- 停止標識（206。標識と路面の「STOP」の両方）: 有効な車線ごとに TrafficSign（`de206`。OpenDRIVE と同じ StVO の番号）。同じ車線で 5 m 以内のものは 1 つに
- 速度標識（274）: その車線の lanelet に `speed_limit`（km/h）、下流へ次の標識まで引き継ぐ（CARLA の車両の速度制限と同じ考え方）。
  標識の届かない lanelet は `location=nonurban`（Germany の規則で事実上の上限なし）
- 作れた量: Town12 で lanelet 7,810・信号 3,109・停止標識 1,723、Town13 で 9,275・3,036・3,461。車線キーの重複は各町 0〜1、
  後続を持つ lanelet は 99.7 % 以上（残りは地図の端）

途中で直したこと: topology は「車線 × 後続道路」ごとに 1 本なので、車線ごとにまとめた（しないと同じ車線が後続の数だけ重複する）。
topology の出口の waypoint は次の道路に属するので、車線キーに入れない。Town12 の長い車線で `Waypoint.next_until_lane_end()` が
segfault するので、`next()` で歩く。

### ルート一覧: Bench2Drive-220 を Lanelet2 で解析（`make lanelet2-routes`）

`src/tools_cosim/lanelet2_routes.py`。leaderboard と同じく GlobalRoutePlanner（1 m）で XML の点をつなぎ、各点の CARLA の車線を
lanelet に引き、連続する lanelet を Lanelet2 の routing graph で確かめる。交差点の中で GRP の点が、同じ入口から出る隣の接続車線に
乗り移ることがある（始点を共有するので走る線は同じ）ので、その lanelet は落としてつなぐ。ルートが越える停止線（同じ場所の
重複は 8 m でまとめる）を数える。

- 220 ルート: lanelet の切れ目（gap）0、lanelet に引けない点 0。信号を越えるルート 58、停止標識を越えるルート 30
- dev10: 停止標識 1（2091）、信号 2（27494, 28198）。A6 の pid で停止標識違反 1 だったのと合う
- 選んだ 10 ルート（`closedloop/routes/stopline10.txt`。ID と注記だけ。XML は実行時に bench2drive220.xml から作る）:
  停止標識 5（2416, 3904, 3189, 3905, 27529）、信号 5（25975, 3144, 3876, 25968, 27582）。
  規則: gap なし・停止線 1 つ以上、1 km あたりの停止線の数で並べ、同数なら短い順、1 町 3 本まで、停止標識と信号を交互に

### 閉ループでの使い方（`B2D_TRAFFIC=lanelet2`、既定は off で従来どおり）

`closedloop/team_code/lanelet2_traffic.py` が毎 tick、自車の lanelet と、そこから routing graph で 60 m 以内に届く lanelet の
規制要素を集め、計画を `adenv.traffic.runtime.constrain_b2d_plan` で時間を付け直す（道は変えない。停止線が計画の先にあっても
見つかるよう、探索だけ 40 m まっすぐ延ばす）。

- 信号の色は CARLA の actor から（Lanelet2 の地図には無い）。赤は停止、黄は a_brake = 3 m/s² で止まれるときだけ停止
- 停止標識は、線の近く（6 m 以内）で 0.1 m/s 未満が 0.5 秒続いたら解除（Bench2Drive の RunningStopTest は 0.1 m/s 未満で停止とみなす）。
  8 m 以内の標識（標識と路面の文字）は 1 つの停止として扱う
- 速度上限は Lanelet2（Germany・車両）の規則で自車の lanelet の値
- 停止線の位置（`B2D_TRAFFIC_GEOM`）: `actor`（既定）は各線を車線に沿って、Bench2Drive が判定に使う位置へ動かす
  （信号は actor の停止 waypoint = RunningRedLightTest の線、停止標識は trigger の中心 = RunningStopTest の基準）。
  `lanelet2` は地図の線のまま。どちらでも、地図の線と actor の位置のずれを信号ごとに `tracker_stats.json` の
  `traffic.geom_offsets_m` に残す（地図の精度がわかる）
- 余裕: 信号の線の 3.5 m 手前（自車の基準点から。前端が約 1 m 手前）、停止標識は `actor` で trigger の中心の 2 m 手前
  （RunningStopTest の 4 m 以内）、`lanelet2` で 3.5 m 手前
- 操舵は元の計画から、スロットルとブレーキは制約後の計画を見る 2 つ目の PID から（PID は計画の最初の点の近くを狙って操舵するので、
  縮めた計画で操舵させない）。追従器（lqr / acados）でも同じ
- 実行: `make b2d-eval ALGO=uniad_tiny CONTROLLER=pid ROUTES=stopline10 TRAFFIC=lanelet2`（結果は `<algo>_<ctrl>_stopline10_l2`）。
  比べる相手は同じルートの `TRAFFIC=off`

### 限界

- 車線変更の辺が無いので、Lanelet2 の経路探索（`getRoute`）は車線変更を含むルートを 1 本の経路にできない。ルートの解析では
  「planner が車線変更を指示した」区間として別に数える
- 停止線は OpenDRIVE の信号の位置で、CARLA の判定の位置（actor の trigger から決まる）とずれうる。ずれの大きさは閉ループで初めてわかる
- 交差点の優先（RightOfWay）・横断歩道は地図に入れていない

## オフライン（run_cosim.py）での限界

nuScenes には信号の色の注釈が無く、地図に速度制限も無い。オフラインで試せるのは「停止線（停止標識・信号の線）で止まる」の
幾何だけで、信号は「赤と仮定」になる。信号の扱いと速度制限は閉ループ（CARLA）で確かめる。

## 決めてほしいこと

1. 正にするライブラリ: A（推奨）/ B（Lanelet2 を正。CARLA の町を変換して使う）/ C（CommonRoad を正）
2. TODO にある「CommonRoad の試作」が別の場所にあるなら、その場所（あれば C との関係を見直す）

## 出典

- Lanelet2（PyPI。1.2.1〜1.2.3 に cp38 の manylinux_2_27 版）: https://pypi.org/project/lanelet2/1.2.3/ 、ソース: https://github.com/fzi-forschungszentrum-informatik/Lanelet2
- lanelet2_traffic_rules（速度制限・優先・通行可否）: https://docs.ros.org/en/jazzy/p/lanelet2_traffic_rules/
- commonroad-scenario-designer（OpenDRIVE → Lanelet2 / CommonRoad の変換。3.8〜3.10 で試験）: https://github.com/CommonRoad/commonroad-scenario-designer
- commonroad-io（PyPI）: https://pypi.org/project/commonroad-io/ 、2024.1: https://pypi.org/project/commonroad-io/2024.1
- CARLA の地図と landmark: https://carla.readthedocs.io/en/0.9.16/core_map/
- nuScenes の信号の色は記録されていない（nuScenes Knowledge Graph）: https://arxiv.org/pdf/2312.09676
- CARLA 0.9.15 の API は b2dzoo コンテナで確認（`Map.get_all_landmarks_of_type`、`TrafficLight.get_stop_waypoints`、`Waypoint.get_landmarks`）
- Bench2Drive の違反判定: `Bench2Drive/scenario_runner/srunner/scenariomanager/scenarioatomics/atomic_criteria.py` の `RunningStopTest`（4 m・0.1 m/s）と `RunningRedLightTest`（停止 waypoint の線を後端が赤で越えたら違反）
