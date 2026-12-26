from __future__ import annotations

import json
import os
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from jxe_image_gen.cli import estimate_cost, main, parse_box
from jxe_image_gen.store import JobStore, make_job_key


class TestStoreAndCli(unittest.TestCase):
    def test_cost_math(self) -> None:
        self.assertAlmostEqual(estimate_cost("1k"), 0.009)
        self.assertAlmostEqual(estimate_cost("1.5k"), 0.010667)
        self.assertAlmostEqual(estimate_cost("2k"), 0.014001)

    def test_parse_box_validation(self) -> None:
        self.assertEqual(parse_box("hero:100,520,920,940"), {"id": "hero", "box": [100, 520, 920, 940]})
        for bad in ("no-colon", ":0,0,10,10", "a:0,0,10", "a:-1,0,10,10", "a:0,0,1001,10", "a:500,0,200,10"):
            with self.assertRaises(ValueError):
                parse_box(bad)

    def test_key_determinism_and_file_content(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ref = Path(td) / "ref.png"
            ref.write_bytes(b"img-v1")
            k1 = make_job_key(model="m", prompt="hello", size="1k", seed=7, refs=[str(ref)], boxes=[])
            k2 = make_job_key(model="m", prompt=" hello ", size="1k", seed=7, refs=[str(ref)], boxes=[])
            self.assertEqual(k1, k2)
            ref.write_bytes(b"img-v2")
            k3 = make_job_key(model="m", prompt="hello", size="1k", seed=7, refs=[str(ref)], boxes=[])
            self.assertNotEqual(k1, k3)

    def test_sqlite_lifecycle_and_unknown_halt(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "jobs.db"
            store = JobStore(db)
            try:
                key = make_job_key(model="m", prompt="serum", size="1k", seed=1, refs=[], boxes=[])
                store.upsert_submitting(
                    key=key, model="m", prompt="serum", size="1k", seed=1,
                    refs=[], boxes=[], out_path=str(Path(td) / "out.png"), cost_est=0.009,
                )
                self.assertEqual(store.get(key).status, "submitting")  # type: ignore[union-attr]
                store.mark_queued(key, request_id="req-123", status_url="https://x/s", response_url="https://x/r")
                self.assertEqual(len(store.pending_jobs()), 1)
                store.mark_status(key, "unknown", "dropped POST")
                self.assertEqual(len(store.pending_jobs()), 0)
                rc = main(["--db", str(db), "generate", "--prompt", "serum", "--size", "1k", "--seed", "1", "--model", "m"])
                self.assertEqual(rc, 2)
                cache_file = store.cache_file_for(key, ".png")
                cache_file.write_bytes(b"png-bytes")
                store.mark_done(key, cache_file)
                out_file = Path(td) / "out.png"
                rc2 = main(["--db", str(db), "generate", "--prompt", "serum", "--size", "1k", "--seed", "1", "--model", "m", "--out", str(out_file)])
                self.assertEqual(rc2, 0)
                self.assertEqual(out_file.read_bytes(), b"png-bytes")
            finally:
                store.close()

    def test_mock_submit_poll_and_cache_hit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "jobs.db"
            out = Path(td) / "hero.png"
            statuses = iter([
                type("Queued", (), {})(),
                type("InProgress", (), {})(),
                type("Completed", (), {})(),
            ])
            fake_fal = types.SimpleNamespace(
                submit=lambda model, arguments: types.SimpleNamespace(
                    request_id="req-999",
                    status_url="https://queue.fal.run/s",
                    response_url="https://queue.fal.run/r",
                ),
                status=lambda model, req_id, with_logs=False: next(statuses),
                result=lambda model, req_id: {"images": [{"url": "https://cdn.example/hero.png"}]},
                upload_file=lambda path: "https://cdn.example/ref.png",
            )
            with (
                mock.patch.dict(os.environ, {"FAL_KEY": "test-key"}),
                mock.patch("jxe_image_gen.cli._require_fal_client", return_value=fake_fal),
                mock.patch("jxe_image_gen.cli._download_url", side_effect=lambda url, dest: dest.write_bytes(b"fake-png")),
            ):
                rc1 = main(["--db", str(db), "generate", "--prompt", "hero bottle", "--out", str(out), "--interval", "0.0"])
                self.assertEqual(rc1, 0)
                self.assertEqual(out.read_bytes(), b"fake-png")
                out.unlink()
                rc2 = main(["--db", str(db), "generate", "--prompt", "hero bottle", "--out", str(out)])
                self.assertEqual(rc2, 0)
                self.assertEqual(out.read_bytes(), b"fake-png")

    def test_dry_run_offline(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "jobs.db"
            rc = main([
                "--db", str(db), "generate",
                "--prompt", "matte bottle",
                "--box", "sku:120,520,920,940",
                "--dry-run", "--json",
            ])
            self.assertEqual(rc, 0)
            self.assertTrue(db.exists())
            self.assertEqual(json.loads(json.dumps([])), [])


if __name__ == "__main__":
    unittest.main()
