"""L0 tests for tools/runs (stdlib unittest; no GPU, no CARLA, no docker, no submodules).

    python3 -m unittest discover -s tests/runs -t .      # or: make check
"""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from tools.runs import compare, ingest_b2d, report, route_subset
from tools.runs.runlib import Run, flatten_numeric, latest, main as runlib_main, validate

FIX = Path(__file__).resolve().parent / "fixtures" / "uniad_tiny_lqr_dev10"
THRESH = Path(__file__).resolve().parents[2] / "runs" / "baselines" / "thresholds.json"


class TmpCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="adenv_runs_"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


class TestRunlib(TmpCase):
    def test_create_write_finalize_validate(self):
        run = Run.create(str(self.tmp), "video", "video/drive01", "uniad2", seed=0, config={"fps": 10})
        man = run.manifest
        for k in ("run_id", "git", "image", "checkpoints", "host", "env", "created_at"):
            self.assertIn(k, man)
        self.assertIn("running", validate(str(run.path))[0])  # not finalized yet
        clip = self.tmp / "c.mp4"
        clip.write_bytes(b"\0")
        rel = run.add_artifact(str(clip), link=True)
        run.add_failure("plan_deviation", 0.8, t=12.5, frame=125, clip=rel)
        run.write_metrics({"plan_jitter_mean": 0.2, "n_failures": 1}, counts={"n_frames": 1000})
        run.finalize(0)
        self.assertEqual(validate(str(run.path)), [])
        self.assertEqual(run.metrics["status"], "ok")
        self.assertEqual(run.failures()[0]["kind"], "plan_deviation")
        self.assertEqual(latest(str(self.tmp)), run.path)

    def test_rejects_bad_names_and_modes(self):
        with self.assertRaises(ValueError):
            Run.create(str(self.tmp), "nope", "b", "p")
        run = Run.create(str(self.tmp), "open_loop", "nuscenes/mini", "vad")
        with self.assertRaises(ValueError):
            run.write_metrics({"L2-1s": 0.4})
        with self.assertRaises(ValueError):
            run.add_failure("Bad Kind")

    def test_missing_clip_is_invalid(self):
        run = Run.create(str(self.tmp), "video", "video/x", "p")
        run.add_failure("plan_jitter", clip="artifacts/missing.mp4")
        run.finalize(0)
        self.assertTrue(any("clip not found" in e for e in validate(str(run.path))))

    def test_finalize_nonzero_marks_failed(self):
        run = Run.create(str(self.tmp), "sim", "worldengine/navtest_failures", "vadv2")
        run.finalize(3)
        self.assertEqual(run.metrics["status"], "failed")
        self.assertEqual(run.manifest["exit_code"], 3)

    def test_flatten_numeric(self):
        self.assertEqual(flatten_numeric({"L2": {"1s": 0.4, "name": "x"}, "ok": True, "3s": 1}),
                         {"l2_1s": 0.4, "m_3s": 1})

    def test_cli_roundtrip(self):
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            runlib_main(["new", "--root", str(self.tmp), "--mode", "open_loop", "--benchmark", "nuscenes/mini",
                         "--planner", "vad"])
        rd = buf.getvalue().strip()
        js = self.tmp / "m.json"
        js.write_text(json.dumps({"L2": {"avg": 0.71}, "Col": {"avg": 0.3}}))
        runlib_main(["metrics", rd, "--from-json", str(js), "--set", "pdms=80.5"])
        runlib_main(["finalize", rd])
        self.assertEqual(Run.open(rd).metrics["metrics"], {"l2_avg": 0.71, "col_avg": 0.3, "pdms": 80.5})
        self.assertEqual(runlib_main(["validate", rd]), 0)


class TestIngestCompareReport(TmpCase):
    def ingest(self, **kw):
        return ingest_b2d.ingest(FIX, str(self.tmp / "runs"), **kw)

    def test_split_tag(self):
        self.assertEqual(ingest_b2d.split_tag("uniad_tiny_lqr_dev10"), ("uniad_tiny", "lqr", "dev10"))
        self.assertEqual(ingest_b2d.split_tag("hydranext_pid_b2d220"), ("hydranext", "pid", "b2d220"))
        self.assertEqual(ingest_b2d.split_tag("weird"), ("weird", "unknown", "custom"))

    def test_ingest(self):
        run = self.ingest()
        self.assertEqual(validate(str(run.path)), [])
        met = run.metrics
        self.assertEqual((met["planner"], met["controller"], met["benchmark"]),
                         ("uniad_tiny", "lqr", "bench2drive/dev10"))
        self.assertEqual(met["metrics"]["collisions"], 4)
        self.assertEqual(met["status"], "ok")
        kinds = sorted(f["kind"] for f in run.failures())
        self.assertEqual(kinds, ["agent_blocked", "collision_layout", "collision_vehicle", "min_speed", "red_light"])
        self.assertTrue((run.path / "raw" / "summary.json").is_file())

    def test_compare_paths(self):
        thr = THRESH
        base = self.ingest()
        bdir = self.tmp / "baselines"
        self.assertEqual(compare.main([str(base.path), "--baselines-dir", str(bdir), "--quiet"]), 3)
        self.assertEqual(compare.main([str(base.path), "--baselines-dir", str(bdir), "--quiet",
                                       "--allow-missing-baseline"]), 0)
        self.assertEqual(compare.main([str(base.path), "--baselines-dir", str(bdir), "--promote"]), 0)
        self.assertTrue((bdir / "bench2drive-dev10__uniad_tiny__lqr.json").is_file())

        same = self.ingest()
        self.assertEqual(compare.main([str(same.path), "--baselines-dir", str(bdir), "--thresholds", str(thr),
                                       "--quiet"]), 0)

        worse = self.ingest()
        worse.write_metrics({"driving_score": 30.0})
        self.assertEqual(compare.main([str(worse.path), "--baselines-dir", str(bdir), "--thresholds", str(thr),
                                       "--quiet"]), 1)
        res = json.loads((worse.path / "compare.json").read_text())
        self.assertIn("driving_score", [r["metric"] for r in res["rows"] if r["verdict"] == "regression"])

        missing = self.ingest()
        doc = missing.metrics
        del doc["metrics"]["success_rate"]
        (missing.path / "metrics.json").write_text(json.dumps(doc))
        self.assertEqual(compare.main([str(missing.path), "--baselines-dir", str(bdir), "--thresholds", str(thr),
                                       "--quiet"]), 2)

        html = report.build(worse)
        self.assertIn("regression", html)
        self.assertIn("collision_vehicle", html)

    def test_table(self):
        a, b = self.ingest(), self.ingest(controller="pid")
        md = compare.table([a.path, b.path])
        self.assertIn("driving_score", md)
        self.assertEqual(md.count("\n"), 4)


class TestRouteSubset(TmpCase):
    def test_subset(self):
        src = self.tmp / "r.xml"
        src.write_text("<routes><route id='1' town='Town01'/><route id='2' town='Town02'/>"
                       "<route id='3' town='Town03'/></routes>")
        self.assertEqual(route_subset.subset(src, self.tmp / "o.xml", n=2), ["1", "2"])
        self.assertEqual(route_subset.subset(src, self.tmp / "o2.xml", ids=["3"]), ["3"])


if __name__ == "__main__":
    unittest.main()
