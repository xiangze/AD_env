#!/usr/bin/env python3
"""
navsim_cosim.py — SparseDriveV2(NAVSIM v1)と追従制御の協調シミュレーション(sparsedrivev2 コンテナ内で実行)

SparseDriveV2 の評価スクリプト(run_pdm_score_navtest_v1_fast.py)は PDM スコアの csv しか残さず、
計画軌道を保存しない。このスクリプトは同じ Hydra 設定・同じデータキャッシュを使って次の 2 段を行う。

  +cosim_mode=export   agent を navtest のキャッシュ上で推論し、計画軌道を npz に保存する
                       (run_cosim.py / rollout_tracking.py に渡せる形式。navsim_plan_io.poses_to_plan_npz)
                       +cosim_out=<npz>  [+cosim_limit=<件数>]
  +cosim_mode=score    計画軌道と、追従器で走らせた軌道(rollout_tracking.py の出力)の両方を
                       NAVSIM v1 の PDM スコアにかけ、トークンごとの csv と差分の要約 json を書く
                       +cosim_plan=<plan npz> +cosim_tracked=<tracked npz> +cosim_out=<summary json>

export は公式の評価コマンドと同じ上書き(agent=sparsedrive_agent, agent.checkpoint_path=...,
+test_cache_path=..., +agent.config.* など)をそのまま受け付ける。score は metric_cache_path が要る。
Makefile.cosim.sparsedrive の export-plan-sv2 / score-sv2-tracked から呼ばれる。
"""
import json
import logging
import os
import sys
from pathlib import Path

import hydra
import navsim
import numpy as np
from hydra.utils import instantiate
from omegaconf import DictConfig

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from navsim_plan_io import load_plan_poses, load_tracked, poses_to_plan_npz, summarize_scores  # noqa: E402

logger = logging.getLogger(__name__)
CONFIG_PATH = os.path.join(os.path.dirname(navsim.__file__), "planning", "script", "config", "pdm_scoring")
CONFIG_NAME = "default_run_pdm_score_fast_v1"


def _to_device(x, device):
    import torch
    if isinstance(x, torch.Tensor):
        return x.to(device)
    if isinstance(x, dict):
        return {k: _to_device(v, device) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(_to_device(v, device) for v in x)
    return x


def export(cfg: DictConfig) -> None:
    import torch
    from torch.utils.data import DataLoader
    from navsim.planning.training.dataset import CacheOnlyDataset

    out = Path(cfg.cosim_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    limit = int(cfg.get("cosim_limit", 0) or 0)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    agent = instantiate(cfg.agent)
    agent.initialize()
    agent = agent.to(device).eval()
    scene_filter = instantiate(cfg.train_test_split.scene_filter)
    dataset = CacheOnlyDataset(
        cache_path=cfg.test_cache_path,
        feature_builders=agent.get_feature_builders(),
        target_builders=agent.get_target_builders(),
        log_names=scene_filter.log_names,
    )
    loader = DataLoader(dataset, batch_size=cfg.dataloader.params.batch_size,
                        num_workers=min(8, cfg.dataloader.params.batch_size), shuffle=False, drop_last=False)
    logger.info("export: %d samples from %s", len(dataset), cfg.test_cache_path)

    tokens, poses, speeds = [], [], []
    with torch.no_grad():
        for features, _targets, toks in loader:
            pred, _ = agent.forward(_to_device(features, device), None)
            traj = pred["trajectory"].float().cpu().numpy()          # (B, K, 3) [x, y, heading]
            st = features.get("status_feature")
            # status_feature = [driving_command(4), ego_velocity(2), ego_acceleration(2)]
            v = (np.linalg.norm(st[:, 4:6].float().numpy(), axis=1) if st is not None and st.shape[1] >= 6
                 else np.linalg.norm(traj[:, 0, :2], axis=1) / 0.5)
            tokens.extend(list(toks))
            poses.append(traj)
            speeds.append(v)
            if limit and len(tokens) >= limit:
                break
    poses = np.concatenate(poses)[: len(tokens)]
    speeds = np.concatenate(speeds)[: len(tokens)]
    if limit:
        tokens, poses, speeds = tokens[:limit], poses[:limit], speeds[:limit]
    dt = float(agent._config.trajectory_sampling.interval_length) if hasattr(agent, "_config") else 0.5
    poses_to_plan_npz(out, tokens, poses, speeds, dt=dt)
    logger.info("export: %d plans (%d poses, dt=%.2f s) -> %s", len(tokens), poses.shape[1], dt, out)
    print(f"[navsim_cosim] exported {len(tokens)} plans -> {out}")


def _score_trajectories(cfg: DictConfig, model_trajectory: dict):
    """公式の run_pdm_score(NAVSIM v1, fast 版)をそのまま使って PDM スコアを計算する。"""
    import pandas as pd
    from nuplan.planning.utils.multithreading.worker_utils import worker_map
    from navsim.navsim_v1.common.dataclasses import SensorConfig
    from navsim.navsim_v1.common.dataloader import MetricCacheLoader, SceneLoader
    from navsim.planning.script.builders.worker_pool_builder import build_worker
    from navsim.planning.script.run_pdm_score_navtest_v1_fast import run_pdm_score

    scene_loader = SceneLoader(
        sensor_blobs_path=None,
        data_path=Path(cfg.navsim_log_path),
        scene_filter=instantiate(cfg.train_test_split.scene_filter),
        sensor_config=SensorConfig.build_no_sensors(),
    )
    MetricCacheLoader(Path(cfg.metric_cache_path))   # パスが無ければここで分かる
    data_points = [
        {"cfg": cfg, "log_file": log_file, "tokens": toks, "model_trajectory": model_trajectory}
        for log_file, toks in scene_loader.get_tokens_list_per_log().items()
        if any(t in model_trajectory for t in toks)
    ]
    rows = worker_map(build_worker(cfg), run_pdm_score, data_points)
    return pd.DataFrame(rows)


def score(cfg: DictConfig) -> None:
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    from navsim.common.dataclasses import Trajectory

    plan = load_plan_poses(cfg.cosim_plan)
    tracked = load_tracked(cfg.cosim_tracked)
    common = sorted(set(plan) & set(tracked))
    if not common:
        raise SystemExit("plan と tracked に共通のトークンがありません")
    dt = float(np.load(cfg.cosim_tracked, allow_pickle=True).get("dt_wp", 0.5))
    K = next(iter(plan.values())).shape[0]
    sampling = TrajectorySampling(num_poses=K, interval_length=dt)

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, src in (("plan", plan), ("tracked", tracked)):
        trajs = {t: Trajectory(src[t], sampling) for t in common}
        df = _score_trajectories(cfg, trajs)
        df.to_csv(out_dir / f"navtest_v1_{name}.csv", index=False)
        results[name] = {r["token"]: r for r in df.to_dict("records") if r.get("valid", True)}
        logger.info("%s: mean PDMS %.4f over %d tokens", name, df.loc[df["valid"], "score"].mean(), int(df["valid"].sum()))

    summary = summarize_scores(results["plan"], results["tracked"], key="score")
    # サブスコア(衝突・走行可能領域・進捗など)の平均も並べる
    metric_cols = [c for c in next(iter(results["plan"].values())).keys()
                   if c not in ("token", "valid") and isinstance(next(iter(results["plan"].values()))[c], (int, float))]
    summary["metrics"] = {
        c: {"plan": float(np.nanmean([results["plan"][t][c] for t in results["plan"] if t in results["tracked"]])),
            "tracked": float(np.nanmean([results["tracked"][t][c] for t in results["tracked"] if t in results["plan"]]))}
        for c in metric_cols
    }
    summary.update({"plan_npz": str(cfg.cosim_plan), "tracked_npz": str(cfg.cosim_tracked),
                    "csv_dir": str(out_dir)})
    out = Path(cfg.cosim_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


@hydra.main(config_path=CONFIG_PATH, config_name=CONFIG_NAME, version_base=None)
def main(cfg: DictConfig) -> None:
    mode = cfg.get("cosim_mode")
    if mode == "export":
        export(cfg)
    elif mode == "score":
        score(cfg)
    else:
        raise SystemExit("+cosim_mode=export または +cosim_mode=score を指定してください")


if __name__ == "__main__":
    main()
