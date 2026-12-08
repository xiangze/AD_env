# ============================================================================
# C4: Lanelet2 maps of the CARLA towns, route list, traffic-rule tests (no CARLA server, no GPU)
#   make lanelet2-fetch     Lanelet2 source + pinned cp38 wheel (external/lock.json) -> external/
#   make lanelet2-maps      external/lanelet2_maps/<Town>.osm/.json from CARLA's OpenDRIVE (~1 min)
#   make lanelet2-routes    Bench2Drive-220 on the maps -> external/lanelet2_routes_220.json and
#                           closedloop/routes/stopline10.txt (ROUTE_SELECT=10)
#   make lanelet2-test      map/route/runtime/tracker tests in the b2dzoo image (Python 3.8 + lanelet2)
# Closed loop with the rules: make b2d-eval ... TRAFFIC=lanelet2 ROUTES=stopline10
# ============================================================================
L2_IMAGE     ?= $(or $(B2D_IMAGE),b2dzoo:latest)
L2_CARLA     ?= $(or $(HOST_DATA_ROOT),/mnt/data)/carla/0.9.15
ROUTE_SELECT ?= 10
L2_B2D       ?= $(CURDIR)/Bench2Drive
L2_RUN = docker run --rm -u $$(id -u):$$(id -g) \
	-v $(CURDIR):/repo:ro -v $(CURDIR)/closedloop/routes:/repo/closedloop/routes \
	-v $(CURDIR)/external:/workspace/external -v $(L2_B2D):/workspace/Bench2Drive:ro \
	-v $(L2_CARLA):/opt/carla:ro -w /repo \
	-e PYTHONPATH=/workspace/external/site:/opt/carla/PythonAPI/carla:/repo/src/tools_cosim \
	-e PYTHONDONTWRITEBYTECODE=1 --entrypoint python $(L2_IMAGE)

##@ C4 交通ルール（Lanelet2）
lanelet2-fetch: ## Lanelet2 のソースと cp38 wheel を external/ に取得（コミットは external/lock.json）
	bash scripts/fetch_external.sh

lanelet2-maps: ## CARLA の OpenDRIVE から全町の Lanelet2 地図を作る（external/lanelet2_maps。サーバ・GPU 不要）
	mkdir -p external/lanelet2_maps
	$(L2_RUN) /repo/src/tools_cosim/carla_lanelet2_map.py --all --out /workspace/external/lanelet2_maps

lanelet2-routes: ## Bench2Drive-220 を Lanelet2 地図で解析し、停止線のあるルート一覧を作る（closedloop/routes/stopline$(ROUTE_SELECT).txt）
	$(L2_RUN) /repo/src/tools_cosim/lanelet2_routes.py \
	  --routes /workspace/Bench2Drive/leaderboard/data/bench2drive220.xml \
	  --out /workspace/external/lanelet2_routes_220.json \
	  --select $(ROUTE_SELECT) --select-out /repo/closedloop/routes/stopline$(ROUTE_SELECT).txt

lanelet2-test: ## 交通ルールのテスト（Lanelet2 地図・ルート・実行時・追従器。b2dzoo イメージ）
	$(L2_RUN) -m pytest -q -p no:cacheprovider tests/test_lanelet2_map.py tests/test_lanelet2_routes.py \
	  tests/test_traffic_runtime.py tests/test_traffic_rules.py tests/test_lanelet2_traffic_offline.py closedloop/tests

.PHONY: lanelet2-fetch lanelet2-maps lanelet2-routes lanelet2-test
