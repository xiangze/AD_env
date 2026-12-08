# AD_env

[日本語](README_jp.md)

A Docker environment for evaluating end-to-end driving planners (UniAD / VAD / SparseDrive / SparseDriveV2 / Hydra-NeXt)
together with tracking controllers (acados MPC / LQR / PID): nuScenes open loop, NAVSIM, and CARLA (Bench2Drive) closed loop.
Upstream code stays as unmodified submodules; this repository adds patches and wrappers.

## Requirements

- Linux and an NVIDIA GPU (tested on an RTX 3080 Ti, 12 GB; the CARLA closed loop is tight on 12 GB)
- Docker and Docker Compose v2 from apt, and the NVIDIA Container Toolkit (section 3 of [docs/environment-and-build.md](docs/environment-and-build.md), in Japanese)
- Data under `${HOST_DATA_ROOT}` (default `/mnt/data`) and weights under `${HOST_CKPT_DIR}` (default `/mnt/ckpts`)

## Getting started

```bash
cp .env.example .env          # data/weight locations and GPU assignment (GPU_*)
make help                     # all targets by section (filter with HELP_FILTER=<regex>)
make gpu-status               # GPU usage

# UniAD open loop on nuScenes mini (the quickest check)
make build-uniad2             # base -> uniad2 image
make eval-mini                # prepare mini -> start uniad2 -> open-loop eval

# Export the plan and run the tracking controllers (replay / rollout)
make export-plan-uniad        # plans/uniad_plan.npz (GPU)
make cosim-uniad-lqr          # replay with LQR
make acados-gen cosim-uniad   # replay with acados
```

The compose files live in `compose/`. To call compose directly, run from the repository root with
`docker compose --project-directory . -f compose/docker-compose.yml -f compose/<x>.yml ...`
(without `--project-directory .`, relative paths resolve against `compose/`). Normally use the Makefile targets.

## Layout

| Path | Contents |
|---|---|
| `Makefile`, `make/*.mk` | Targets (listed by `make help`) |
| `compose/` | `docker-compose.yml` and per-track overlays (`acados.yml`, `multimodel.yml`, `sparsedrive*.yml`, `b2dzoo.yml`) |
| `docker/` | `<name>.Dockerfile`, their `.dockerignore`, and per-image support files |
| `src/control/` | Tracking control (`run_cosim.py`, `lqr_tracker.py`, `uniad_vad_acados_mpc.py`) |
| `src/adenv/` | Shared code (reference generation `adenv.control`, plan.npz validation `adenv.plan_npz`) |
| `src/tools_cosim/` | Plan export, rollout and summary scripts |
| `src/tools_eval/` | Collects every track's metrics into one table (`collect_metrics.py`) |
| `closedloop/` | CARLA closed-loop agents and the tracker (`trajectory_tracker.py`) |
| `scripts/` | Data preparation, GPU checks and other scripts |
| `tests/`, `scripts/tests/`, `closedloop/tests/` | Tests (no GPU or submodules needed) |
| `docs/` | Documentation (below) |

## Documentation

Most documents are in Japanese.

| Document | Contents |
|---|---|
| [AD_env_evaluation_map.md](AD_env_evaluation_map.md) | **Overview**: containers and data flow, open vs closed loop, compose/Makefile mapping, command cheat sheet, GPU assignment |
| [docs/environment-and-build.md](docs/environment-and-build.md) | Environment and build design: model × data tracks, shared data, host prerequisites, build pitfalls, version pinning |
| [docs/README_docker_en.md](docs/README_docker_en.md) ([Japanese](docs/README_docker_jp.md)) | Running UniAD with Docker, from setup to inference |
| [docs/README_b2dzoo.md](docs/README_b2dzoo.md) | CARLA closed loop (Bench2DriveZoo based; UniAD / VAD / Hydra-NeXt) |
| [docs/datadir.md](docs/datadir.md) | Tree of the data directory (`$DATA_ROOT`) |
| [docs/plan_npz_spec.md](docs/plan_npz_spec.md) | plan.npz (the plan hand-off file) specification |
| [docs/reference_diff.md](docs/reference_diff.md) | Reference-generation decisions and how the four pre-merge implementations differed |
| [docs/baseline.md](docs/baseline.md) | Evaluation baselines (open loop, tracking) and what replay / rollout mean |
| [docs/results_summary.md](docs/results_summary.md) | One-page summary of all results so far (open loop, tracking, CARLA closed loop, stop lines) |
| [docs/c4_traffic_rules.md](docs/c4_traffic_rules.md) | Traffic rules (stop lines, lights, speed limits): library survey, Lanelet2 maps from CARLA, route list, closed-loop use |
| [docs/metrics.md](docs/metrics.md) | Metric names and definitions for the all-track table (`make collect-metrics` → `docs/metrics_table.csv`) |
| [runs/README.md](runs/README.md) | Where evaluation results (runs/) go and how they are compared |
| [AGENTS.md](AGENTS.md), [CLAUDE.md](CLAUDE.md), [TODO.md](TODO.md) | Instructions and the work list for coding agents (Claude Code / Codex) |
| [docs/legacy/](docs/legacy/) | The previous README (host venv setup; [English](docs/legacy/venv_setup_en.md) / [Japanese](docs/legacy/venv_setup_jp.md)) |

## Tests

```bash
python -m pytest -q scripts/tests closedloop/tests tests/test_golden_plan_to_reference.py tests/test_plan_npz.py tests/test_make_help.py tests/test_collect_metrics.py tests/test_score_tracked.py tests/test_traffic_rules.py tests/test_traffic_rollout.py tests/test_traffic_runtime.py tests/test_lanelet2_routes.py
make check                     # the check target of Makefile.runs (runs/ contract, video_eval)
```

CI (`.github/workflows/ci.yml`) runs the pytest above plus compose validation, `make -n`, shellcheck and hadolint, CPU only.
