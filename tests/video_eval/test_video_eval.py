"""L0 tests for video_eval on synthetic drives (numpy only; skipped if numpy is missing)."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None


@unittest.skipIf(np is None, "numpy not installed")
class TestVideoEval(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="video_eval_"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_geometry_roundtrips(self):
        from video_eval.geometry import quat_to_rot, rot_to_quat, umeyama, lidar_xy_to_flu
        q = np.array([[0.1, -0.2, 0.3, 0.9], [0, 0, 0, 1], [0.7, 0.1, 0, 0.1]])
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        q2 = rot_to_quat(quat_to_rot(q))
        self.assertTrue(np.allclose(np.abs(np.sum(q * q2, 1)), 1, atol=1e-9))
        rng = np.random.default_rng(0)
        src = rng.standard_normal((50, 3))
        R = quat_to_rot(q[:1])[0]
        s, R2, t = umeyama(src, 2.5 * src @ R.T + [1, 2, 3])
        self.assertAlmostEqual(s, 2.5, places=6)
        self.assertTrue(np.allclose(R2, R, atol=1e-6))
        self.assertTrue(np.allclose(lidar_xy_to_flu([[1.0, 5.0]]), [[5.0, -1.0]]))

    def test_slam_errors_and_budget(self):
        from video_eval import synth
        from video_eval.errors import ErrorBudget, align_sim3, ate_rmse, ego_future_errors
        from video_eval.stages import to_ego
        from video_eval.contracts import Trajectory
        from video_eval.stages import level_mount
        gt = synth.drive(60)
        cam = synth.to_camera(gt, scale=0.4, noise=0.0)          # monocular SLAM: unknown scale
        gt_cam = Trajectory(gt.t, gt.T @ level_mount())
        al, (s, _, _) = align_sim3(cam.t, cam.T, gt_cam.t, gt_cam.T)   # align in the CAMERA frame
        self.assertAlmostEqual(s, 2.5, places=3)
        self.assertLess(ate_rmse(cam.t, al, gt_cam.t, gt_cam.T), 1e-6)
        # converting to ego BEFORE fixing scale corrupts the poses by the lever arm:
        bad = to_ego(cam)
        al_bad, _ = align_sim3(bad.t, bad.T, gt.t, gt.T)
        self.assertGreater(ate_rmse(bad.t, al_bad, gt.t, gt.T), 0.1)
        noisy = to_ego(synth.to_camera(gt, scale=1.0, noise=0.05))
        err = ego_future_errors(noisy.t, noisy.T, gt.t, gt.T, stride=5)
        b = ErrorBudget.default().fit(slam_err=err)
        self.assertTrue(b.calibrated["slam"])
        self.assertTrue(np.all(b.slam > 0))
        b.save(self.tmp / "b.json")
        self.assertTrue(np.allclose(ErrorBudget.load(self.tmp / "b.json").slam, b.slam))

    def test_scale_from_speed(self):
        from video_eval import synth
        from video_eval.stages import scale_from_speed, to_ego
        gt = synth.drive(60)
        cam = synth.to_camera(gt, scale=0.3)
        v = np.linalg.norm(np.gradient(gt.xyz[:, :2], gt.t, axis=0), axis=1)
        scaled_cam, scale = scale_from_speed(cam, gt.t, v)
        scaled = to_ego(scaled_cam)
        self.assertAlmostEqual(float(np.median(scale)), 1 / 0.3, delta=0.15)
        d_gt = np.linalg.norm(gt.xyz[-1] - gt.xyz[0])
        d_sc = np.linalg.norm(scaled.xyz[-1] - scaled.xyz[0])
        self.assertLess(abs(d_sc - d_gt) / d_gt, 0.05)

    def test_rules_find_injected_fault_only(self):
        from video_eval import synth
        from video_eval.candidates import extract
        from video_eval.errors import ErrorBudget
        from video_eval.rules import evaluate, summarize
        gt = synth.drive(120)
        plans = synth.plans(gt, faults=((30.0, 32.0, "swerve"), (90.0, 91.0, "brake")))
        evals = evaluate(plans, gt, ErrorBudget.default())
        cands = extract(evals)
        peaks = sorted(c.t_peak for c in cands)
        self.assertEqual(len(cands), 2, [c.to_json() for c in cands])
        self.assertTrue(29 <= peaks[0] <= 33 and 89 <= peaks[1] <= 92, peaks)
        self.assertIn("deviation", cands[0].kinds)
        m = summarize(evals)
        self.assertGreater(m["n_evaluated"], 200)

    def test_low_confidence_marks_unreliable(self):
        from video_eval import synth
        from video_eval.candidates import extract
        from video_eval.errors import ErrorBudget
        from video_eval.rules import evaluate
        gt = synth.drive(120)
        gt.conf[(gt.t > 28) & (gt.t < 40)] = 0.2        # SLAM lost tracking around the fault
        evals = evaluate(synth.plans(gt), gt, ErrorBudget.default())
        cands = extract(evals)
        self.assertTrue(cands and not cands[0].reliable)

    def test_calibrated_budget_controls_false_positives(self):
        """With a budget calibrated on the same SLAM noise level, fault-free plans rarely exceed z=3."""
        from video_eval import synth
        from video_eval.calibrate import calibrate
        from video_eval.contracts import Trajectory
        from video_eval.rules import evaluate
        from video_eval.stages import level_mount, to_ego
        gt = synth.drive(120, seed=3)
        cam = synth.to_camera(gt, scale=1.0, noise=0.03, seed=4)       # metric already, noisy
        est = to_ego(cam)
        plans_real = synth.plans(gt, faults=(), seed=6)
        budget, rep = calibrate(gt, est, plans_real, None)
        evals = evaluate(plans_real, est, budget)
        zmax = np.array([e.z.max() for e in evals])
        self.assertLess(float(np.mean(zmax > 3.0)), 0.05, rep)

    def test_pipeline_writes_valid_run(self):
        from tools.runs.runlib import validate
        from video_eval import synth
        from video_eval.contracts import save_plans, save_tum
        from video_eval.pipeline import main
        gt = synth.drive(120)
        cam = synth.to_camera(gt, scale=0.37, noise=0.01)
        save_tum(cam, self.tmp / "slam.tum")
        v = np.linalg.norm(np.gradient(gt.xyz[:, :2], gt.t, axis=0), axis=1)
        np.savetxt(self.tmp / "speed.csv", np.c_[gt.t, v], delimiter=",", header="t,speed")
        save_plans(synth.plans(gt), self.tmp / "plans.jsonl")
        import contextlib, io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = main(["--benchmark", "video/synthetic", "--planner", "oracle_noisy",
                       "--slam-tum", str(self.tmp / "slam.tum"), "--speed-csv", str(self.tmp / "speed.csv"),
                       "--plans", str(self.tmp / "plans.jsonl"), "--runs-root", str(self.tmp / "runs")])
        self.assertEqual(rc, 0)
        run = Path(buf.getvalue().strip().splitlines()[-1])
        self.assertEqual(validate(str(run)), [])
        met = json.loads((run / "metrics.json").read_text())
        self.assertEqual(met["status"], "partial")          # default budget is uncalibrated
        self.assertGreaterEqual(met["metrics"]["n_failures"], 1)
        self.assertTrue((run / "artifacts" / "frames.csv").is_file())

    def test_calibrate_cli(self):
        from video_eval import synth
        from video_eval.calibrate import main
        from video_eval.contracts import save_plans, save_tum
        from video_eval.stages import to_ego
        gt = synth.drive(60)
        save_tum(gt, self.tmp / "gt.tum")
        est = to_ego(synth.to_camera(gt, scale=1.0, noise=0.03))
        save_tum(est, self.tmp / "est.tum")
        save_plans(synth.plans(gt, faults=()), self.tmp / "real.jsonl")
        save_plans(synth.plans(gt, faults=(), model_noise=0.2, seed=5), self.tmp / "synth.jsonl")
        import contextlib, io
        with contextlib.redirect_stdout(io.StringIO()):
            rc = main(["--gt", str(self.tmp / "gt.tum"), "--est", str(self.tmp / "est.tum"),
                       "--plans-real", str(self.tmp / "real.jsonl"), "--plans-synth", str(self.tmp / "synth.jsonl"),
                       "--out", str(self.tmp / "budget.json")])
        self.assertEqual(rc, 0)
        b = json.loads((self.tmp / "budget.json").read_text())
        self.assertTrue(all(b["calibrated"].values()))


if __name__ == "__main__":
    unittest.main()
