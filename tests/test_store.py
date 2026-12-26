from __future__ import annotations

import json
import os
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from jxe_image_gen.cli import TIERS, dimensions_for_aspect, estimate_cost, main, parse_box, resolve_tier_model
from jxe_image_gen.store import JobStore, make_job_key


class TestStoreAndCli(unittest.TestCase):
    def test_cost_math(self) -> None:
        self.assertAlmostEqual(estimate_cost("1k", "low"), 0.005)
        self.assertAlmostEqual(estimate_cost("1k", "medium"), 0.009)
        self.assertAlmostEqual(estimate_cost("1.5k", "medium"), 0.011)
        self.assertAlmostEqual(estimate_cost("2k", "medium"), 0.014)
        self.assertAlmostEqual(estimate_cost("4k", "medium"), 0.036)
        self.assertAlmostEqual(estimate_cost("1k", "high"), 0.015)
        self.assertAlmostEqual(estimate_cost("2k", "high"), 0.04)
        self.assertAlmostEqual(estimate_cost("4k", "high"), 0.11)

    def test_tier_routing_and_guards(self) -> None:
        self.assertEqual(resolve_tier_model("low", "1k", False, False, False, "1:1")[0], "fal-ai/flux-2/klein/4b")
        self.assertEqual(resolve_tier_model("medium", "1k", False, False, False, "1:1")[0], "blackforestlabs/flux-3/klein/text-to-image")
        # --box alone stays on text-to-image; --ref routes to edit-image.
        self.assertEqual(resolve_tier_model("medium", "1k", False, True, False, "16:9")[0], "blackforestlabs/flux-3/klein/text-to-image")
        self.assertEqual(resolve_tier_model("medium", "1k", True, False, False, "auto")[0], "blackforestlabs/flux-3/klein/edit-image")
        self.assertEqual(resolve_tier_model("high", "1k", False, False, False, "4:5")[0], "blackforestlabs/flux-3.1/fast/text-to-image")
        self.assertEqual(resolve_tier_model("high", "2k", True, False, False, "auto")[0], "blackforestlabs/flux-3.1/fast/edit-image")
        self.assertEqual(
            resolve_tier_model("low", "1k", False, False, False, "1:1", "cf"),
            ("@cf/black-forest-labs/flux-2-klein-4b", 0.0),
        )
        self.assertEqual(
            resolve_tier_model("low", "1k", True, False, False, "16:9", "cf"),
            ("@cf/black-forest-labs/flux-2-klein-4b", 0.0),
        )
        with self.assertRaises(RuntimeError):
            resolve_tier_model("low", "1k", True, False, False, "auto", "cf")
        with self.assertRaises(RuntimeError):
            resolve_tier_model("medium", "1k", False, False, False, "1:1", "cf")
        with self.assertRaises(RuntimeError):
            resolve_tier_model("high", "1k", False, False, False, "1:1", "cf")
        with self.assertRaises(RuntimeError):
            resolve_tier_model("low", "1k", False, True, False, "1:1", "cf")
        self.assertEqual(dimensions_for_aspect("1k", "1:1"), (1024, 1024))
        self.assertEqual(dimensions_for_aspect("1k", "16:9"), (1360, 768))
        with self.assertRaises(RuntimeError):
            resolve_tier_model("medium", "1k", False, False, False, None)
        with self.assertRaises(RuntimeError):
            resolve_tier_model("medium", "1k", False, False, False, "auto")
        with self.assertRaises(RuntimeError):
            resolve_tier_model("low", "2k", False, False, False, "1:1")
        with self.assertRaises(RuntimeError):
            resolve_tier_model("low", "1k", False, True, False, "1:1")
        with self.assertRaises(RuntimeError):
            resolve_tier_model("low", "1k", True, False, False, "1:1")
        with self.assertRaises(RuntimeError):
            resolve_tier_model("high", "1.5k", False, False, False, "1:1")
        with self.assertRaises(RuntimeError):
            resolve_tier_model("high", "1k", False, False, True, "1:1")
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "jobs.db"
            self.assertEqual(main(["--db", str(db), "generate", "--prompt", "x", "--dry-run"]), 2)
            self.assertEqual(main(["--db", str(db), "generate", "--prompt", "x", "--aspect-ratio", "auto", "--dry-run"]), 2)
            self.assertEqual(main(["--db", str(db), "generate", "--prompt", "x", "--aspect-ratio", "1:1", "--high", "--size", "1.5k", "--dry-run"]), 2)
            self.assertEqual(main(["--db", str(db), "generate", "--prompt", "x", "--aspect-ratio", "1:1", "--high", "--seed", "7", "--dry-run"]), 2)
            self.assertEqual(main(["--db", str(db), "generate", "--prompt", "x", "--aspect-ratio", "16:9", "--high", "--size", "2k", "--box", "a:100,200,500,600", "--dry-run"]), 0)
            self.assertEqual(main(["--db", str(db), "generate", "--prompt", "x", "--aspect-ratio", "1:1", "--low", "--size", "2k", "--dry-run"]), 2)
            self.assertEqual(main(["--db", str(db), "generate", "--prompt", "x", "--aspect-ratio", "1:1", "--low", "--box", "a:0,0,50,50", "--dry-run"]), 2)
            self.assertEqual(main(["--db", str(db), "generate", "--prompt", "x", "--aspect-ratio", "1:1", "--cf", "--dry-run"]), 2)
            self.assertEqual(main(["--db", str(db), "generate", "--prompt", "x", "--aspect-ratio", "1:1", "--cf", "--low", "--dry-run"]), 0)
            self.assertEqual(main(["--db", str(db), "generate", "--prompt", "x", "--aspect-ratio", "1:1", "--cf", "--low", "--box", "sku:100,200,800,900", "--dry-run"]), 2)
            self.assertEqual(main(["--db", str(db), "generate", "--prompt", "x", "--aspect-ratio", "auto", "--ref", "x.png", "--cf", "--low", "--dry-run"]), 2)

    def test_parse_box_validation(self) -> None:
        self.assertEqual(
            parse_box("hero:100,520,920,940"),
            {"label": "hero", "description": "hero", "box": {"x_min": 0.52, "y_min": 0.1, "x_max": 0.94, "y_max": 0.92}},
        )
        self.assertEqual(
            parse_box("sku:100,520,920,940:matte glass bottle"),
            {"label": "sku", "description": "matte glass bottle", "box": {"x_min": 0.52, "y_min": 0.1, "x_max": 0.94, "y_max": 0.92}},
        )
        for bad in ("no-colon", ":0,0,10,10", "a:0,0,10", "a:-1,0,10,10", "a:0,0,1001,10", "a:500,0,200,10"):
            with self.assertRaises(ValueError):
                parse_box(bad)

    def test_key_determinism_and_file_content(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ref = Path(td) / "ref.png"
            ref.write_bytes(b"img-v1")
            k1 = make_job_key(model="m", prompt="hello", size="1k", aspect_ratio="1:1", seed=7, refs=[str(ref)], boxes=[])
            k2 = make_job_key(model="m", prompt=" hello ", size="1k", aspect_ratio="1:1", seed=7, refs=[str(ref)], boxes=[])
            self.assertEqual(k1, k2)
            k_ar = make_job_key(model="m", prompt="hello", size="1k", aspect_ratio="16:9", seed=7, refs=[str(ref)], boxes=[])
            self.assertNotEqual(k1, k_ar)
            ref.write_bytes(b"img-v2")
            k3 = make_job_key(model="m", prompt="hello", size="1k", aspect_ratio="1:1", seed=7, refs=[str(ref)], boxes=[])
            self.assertNotEqual(k1, k3)

    def test_sqlite_lifecycle_and_unknown_halt(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "jobs.db"
            store = JobStore(db)
            try:
                key = make_job_key(model=TIERS["medium"]["text_to_image"], prompt="serum", size="1k", aspect_ratio="1:1", seed=1, refs=[], boxes=[])
                store.upsert_submitting(
                    key=key, model=TIERS["medium"]["text_to_image"], prompt="serum", size="1k", seed=1,
                    refs=[], boxes=[], out_path=str(Path(td) / "out.png"), cost_est=0.009,
                )
                self.assertEqual(store.get(key).status, "submitting")  # type: ignore[union-attr]
                store.mark_queued(key, request_id="req-123", status_url="https://x/s", response_url="https://x/r")
                self.assertEqual(len(store.pending_jobs()), 1)
                store.mark_status(key, "unknown", "dropped POST")
                self.assertEqual(len(store.pending_jobs()), 0)
                rc = main(["--db", str(db), "generate", "--prompt", "serum", "--size", "1k", "--aspect-ratio", "1:1", "--seed", "1", "--medium"])
                self.assertEqual(rc, 2)
                cache_file = store.cache_file_for(key, ".png")
                cache_file.write_bytes(b"png-bytes")
                store.mark_done(key, cache_file)
                out_file = Path(td) / "out.png"
                rc2 = main(["--db", str(db), "generate", "--prompt", "serum", "--size", "1k", "--aspect-ratio", "1:1", "--seed", "1", "--medium", "--out", str(out_file)])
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
                rc1 = main(["--db", str(db), "generate", "--prompt", "hero bottle", "--aspect-ratio", "4:5", "--out", str(out), "--interval", "0.0"])
                self.assertEqual(rc1, 0)
                self.assertEqual(out.read_bytes(), b"fake-png")
                out.unlink()
                rc2 = main(["--db", str(db), "generate", "--prompt", "hero bottle", "--aspect-ratio", "4:5", "--out", str(out)])
                self.assertEqual(rc2, 0)
                self.assertEqual(out.read_bytes(), b"fake-png")

    def test_cf_mock_and_cache_hit(self) -> None:
        import base64

        b64 = base64.b64encode(b"\xff\xd8\xffcf-jpg").decode("ascii")
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "jobs.db"
            out = Path(td) / "cf.png"
            out_jpg = Path(td) / "cf.jpg"
            # Missing CF creds must exit 2 before inserting any ledger row.
            with (
                mock.patch("jxe_image_gen.cli._load_dotenv"),
                mock.patch.dict(os.environ, {}, clear=True),
            ):
                with self.assertRaises(SystemExit) as cm:
                    main(["--db", str(db), "generate", "--cf", "--low", "--prompt", "no key", "--aspect-ratio", "1:1"])
                self.assertEqual(cm.exception.code, 2)
                st = JobStore(db)
                try:
                    self.assertEqual(st.list_jobs(), [])
                finally:
                    st.close()
            with (
                mock.patch.dict(os.environ, {"CLOUDFLARE_ACCOUNT_ID": "acct123", "CLOUDFLARE_API_TOKEN": "tok123"}),
                mock.patch("jxe_image_gen.cli._cf_post", return_value={"success": True, "result": {"image": b64}}) as m_post,
            ):
                rc1 = main([
                    "--db", str(db), "generate",
                    "--cf", "--low", "--prompt", "serum bottle", "--aspect-ratio", "1:1",
                    "--out", str(out),
                ])
                self.assertEqual(rc1, 0)
                self.assertEqual(out_jpg.read_bytes(), b"\xff\xd8\xffcf-jpg")
                self.assertEqual(m_post.call_count, 1)
                out_jpg.unlink()
                rc2 = main([
                    "--db", str(db), "generate",
                    "--cf", "--low", "--prompt", "serum bottle", "--aspect-ratio", "1:1",
                    "--out", str(out_jpg),
                ])
                self.assertEqual(rc2, 0)
                self.assertEqual(out_jpg.read_bytes(), b"\xff\xd8\xffcf-jpg")
                self.assertEqual(m_post.call_count, 1)

    def test_dry_run_offline(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "jobs.db"
            rc = main([
                "--db", str(db), "generate",
                "--prompt", "matte bottle",
                "--aspect-ratio", "16:9",
                "--box", "sku:120,520,920,940",
                "--dry-run", "--json",
            ])
            self.assertEqual(rc, 0)
            self.assertTrue(db.exists())
            self.assertEqual(json.loads(json.dumps([])), [])


if __name__ == "__main__":
    unittest.main()
