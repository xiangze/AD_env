#!/usr/bin/env python3
"""
dump_plan.py — UniAD / VAD の planning 出力(将来 ego 軌道)を npz に書き出す

AD_env 側で管理するスクリプト。UniAD/VAD の upstream ソースは一切変更しない。
対象コンテナ(uniad2 / vad)にマウントして実行する。モデルを import して
dataloader を自前で回し、各サンプルの planning 軌道 (M,2) を集めて npz 保存する。

出力 npz:
    waypoints : (T_frames, M, 2)  ego 座標系の将来 waypoint 列(run_cosim がそのまま読む)
    v         : (T_frames,)       先頭速度(あれば。無ければ省略)

まずキー構造を確認する(最初の1サンプルの leaf 配列の shape とキーパスを表示):
    python dump_plan.py --model uniad \
        --config projects/configs/stage2_e2e/base_e2e.py \
        --ckpt ckpts/uniad_base_e2e.pth --probe

確認できたら本番(--traj-key でキーパスを明示できる):
    python dump_plan.py --model uniad \
        --config projects/configs/stage2_e2e/base_e2e.py \
        --ckpt ckpts/uniad_base_e2e.pth \
        --out /workspace/UniAD/work_dirs/plan.npz
"""
import argparse, os
import numpy as np
import torch


def _to_np(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def iter_leaves(obj, path=""):
    """ネストした dict/list/tuple を辿り、(キーパス, 配列) を列挙する。"""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from iter_leaves(v, f"{path}.{k}" if path else str(k))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield from iter_leaves(v, f"{path}[{i}]")
    elif isinstance(obj, (torch.Tensor, np.ndarray)):
        yield path, _to_np(obj)


def find_traj(result, want_substr=("sdc", "plan", "ego_fut", "traj")):
    """planning 軌道らしい leaf を探す。最後から2番目の次元が時刻数(5..12)、末尾が2。"""
    best = None
    for path, arr in iter_leaves(result):
        if arr.ndim >= 2 and arr.shape[-1] == 2:
            t = arr.shape[-2]
            if 3 <= t <= 16:
                score = sum(s in path.lower() for s in want_substr)
                if best is None or score > best[0]:
                    best = (score, path, arr)
    return None if best is None else (best[1], best[2])


def extract_waypoints(model_name, result, traj_key=None):
    """結果 dict から (M,2) の waypoint 列を取り出す。"""
    # 明示キーパス指定があればそれを辿る
    if traj_key:
        cur = result
        for tok in traj_key.replace("]", "").replace("[", ".").split("."):
            if tok == "":
                continue
            cur = cur[int(tok)] if tok.isdigit() else cur[tok]
        arr = _to_np(cur)
    else:
        found = find_traj(result)
        if found is None:
            return None
        arr = found[1]

    # 形を (M,2) に正規化
    arr = np.asarray(arr, dtype=float)
    if arr.ndim == 3:
        # VAD: (fut_mode, T, 2) → command で mode 選択(cmd があれば)
        if model_name == "vad":
            cmd = None
            for path, a in iter_leaves(result):
                if "cmd" in path.lower() and a.size in (3, 1):
                    cmd = int(np.argmax(a)) if a.size == 3 else int(a.reshape(-1)[0])
            arr = arr[cmd if cmd is not None else 0]
        else:
            arr = arr[0]
    # UniAD の累積軌道化が必要な場合は、必要に応じて np.cumsum(arr,0) をここで(モデル仕様に合わせる)
    return arr  # (M,2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["uniad", "vad"], required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="work_dirs/plan.npz")
    ap.add_argument("--traj-key", default=None, help="結果 dict 内の軌道キーパス(例: planning.result_planning.sdc_traj)")
    ap.add_argument("--max-frames", type=int, default=0, help="0 で全件")
    ap.add_argument("--probe", action="store_true", help="最初の1件の leaf 配列構造を表示して終了")
    args = ap.parse_args()

    # mmdet3d/mmcv API(UniAD=1.0.0rc6, VAD=0.17.1 いずれも同系 API)
    import mmcv
    from mmcv import Config
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint
    from mmdet3d.datasets import build_dataset, build_dataloader
    from mmdet3d.models import build_model

    cfg = Config.fromfile(args.config)
    import importlib, sys, os
    # UniAD/VAD の plugin を動的 import してレジストリに登録する(本家 test.py と同じ)
    if cfg.get("plugin", False):
        sys.path.insert(0, os.getcwd())          # /workspace/UniAD を import 起点に
        plugin_dir = cfg.get("plugin_dir", "projects/mmdet3d_plugin/")
        _module_dir = os.path.dirname(plugin_dir)
        _module_path = _module_dir.replace("/", ".")
        while _module_path.endswith("."):
            _module_path = _module_path[:-1]
        importlib.import_module(_module_path)     # 例: projects.mmdet3d_plugin

    if hasattr(cfg, "plugin_dir"):
        import importlib, sys
        sys.path.insert(0, os.getcwd())
    cfg.model.pretrained = None
    cfg.data.test.test_mode = True

    dataset = build_dataset(cfg.data.test)
    loader = build_dataloader(dataset, samples_per_gpu=1, workers_per_gpu=1,
                              dist=False, shuffle=False)

    model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    load_checkpoint(model, args.ckpt, map_location="cpu")
    model = MMDataParallel(model, device_ids=[0]).eval()

    waypoints, vels = [], []
    for i, data in enumerate(loader):
        with torch.no_grad():
            result = model(return_loss=False, rescale=True, **data)
        r0 = result[0] if isinstance(result, (list, tuple)) else result

        if args.probe:
            print("=== leaf arrays in result[0] ===")
            for path, arr in iter_leaves(r0):
                print(f"{path:60s} {tuple(arr.shape)}")
            print("\n--- find_traj の推定 ---")
            f = find_traj(r0)
            print("推定キーパス:", f[0] if f else "見つからず",
                  "shape:", f[1].shape if f else None)
            return

        wp = extract_waypoints(args.model, r0, args.traj_key)
        if wp is None:
            raise RuntimeError(f"frame {i}: 軌道が見つからない。--probe で構造確認し --traj-key 指定を")
        waypoints.append(wp.astype(np.float32))
        if args.max_frames and i + 1 >= args.max_frames:
            break

    # M が揃わない場合に備え、最短 M に切り詰めて stack
    M = min(w.shape[0] for w in waypoints)
    arr = np.stack([w[:M] for w in waypoints], axis=0)  # (T,M,2)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez(args.out, waypoints=arr)
    print(f"saved {arr.shape} -> {args.out}")


if __name__ == "__main__":
    main()
