"""Minimal UNIX CLI for FLUX 3 Image Klein via fal.ai.

Commands:
  generate  Submit a new image/edit job (resumes queued or returns cached hit)
  poll      Resume polling queued/in_progress jobs in SQLite ledger
  list      Show recorded jobs
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

from .store import DEFAULT_DB_PATH, Job, JobStore, make_job_key

TIERS: dict[str, dict[str, Any]] = {
    "low": {
        "enabled": True,
        "text_to_image": "fal-ai/flux/schnell",
        "edit_image": None,
        "allowed_sizes": ("1k",),
        "prices_usd": {"1k": 0.003},
    },
    "medium": {
        "enabled": True,
        "text_to_image": "blackforestlabs/flux-3/klein/text-to-image",
        "edit_image": "blackforestlabs/flux-3/klein/edit-image",
        "allowed_sizes": ("1k", "1.5k", "2k", "4k"),
        "prices_usd": {"1k": 0.009, "1.5k": 0.011, "2k": 0.014, "4k": 0.036},
    },
    "high": {
        "enabled": False,
        "text_to_image": "blackforestlabs/flux-3.1/fast/text-to-image",
        "edit_image": "blackforestlabs/flux-3.1/fast/edit-image",
        "allowed_sizes": ("1k", "1.5k", "2k", "4k"),
        "prices_usd": {"1k": 0.015, "1.5k": 0.020, "2k": 0.025, "4k": 0.060},
    },
}

SIZE_MAP: dict[str, tuple[int, int]] = {
    "1k": (1024, 1024),
    "1.5k": (1440, 1440),
    "2k": (2048, 2048),
    "4k": (4096, 4096),
}


def resolve_tier_model(tier: str, size: str, has_refs: bool, has_boxes: bool = False) -> tuple[str, float]:
    cfg = TIERS[tier]
    if not cfg["enabled"]:
        raise RuntimeError(f"Tier '--{tier}' is currently disabled")
    if size not in cfg["allowed_sizes"]:
        allowed = ", ".join(cfg["allowed_sizes"])
        raise RuntimeError(f"Tier '--{tier}' only allows size(s): {allowed}")
    if (has_refs or has_boxes) and not cfg["edit_image"]:
        raise RuntimeError(f"Tier '--{tier}' ({cfg['text_to_image']}) does not support --box/--ref; use --medium")
    # fal.ai supports bounding_boxes on text-to-image too; edit-image requires image_urls (--ref).
    model = cfg["edit_image"] if has_refs else cfg["text_to_image"]
    return str(model), float(cfg["prices_usd"][size])


def estimate_cost(size: str, tier: str = "medium") -> float:
    return float(TIERS[tier]["prices_usd"][size])


def parse_box(raw: str) -> dict[str, Any]:
    """Parse 'id:ymin,xmin,ymax,xmax' with coordinates on 0..1000 grid."""
    if ":" not in raw:
        raise ValueError(f"Invalid --box '{raw}': expected 'id:ymin,xmin,ymax,xmax'")
    box_id, coords_str = raw.split(":", 1)
    box_id = box_id.strip()
    if not box_id:
        raise ValueError(f"Invalid --box '{raw}': empty id")
    parts = [p.strip() for p in coords_str.split(",")]
    if len(parts) != 4:
        raise ValueError(f"Invalid --box '{raw}': expected 4 coordinates")
    ymin, xmin, ymax, xmax = (int(p) for p in parts)
    for v in (ymin, xmin, ymax, xmax):
        if not (0 <= v <= 1000):
            raise ValueError(f"Invalid --box '{raw}': coordinates must be 0..1000")
    if ymin >= ymax or xmin >= xmax:
        raise ValueError(f"Invalid --box '{raw}': require ymin < ymax and xmin < xmax")
    return {"label": box_id, "box": [round(v / 1000, 4) for v in (ymin, xmin, ymax, xmax)]}


def _copy_if_requested(src: Path, out_path: str | None) -> Path:
    if not out_path:
        return src
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)
    return dest


def _extract_image_url(result: dict[str, Any]) -> str:
    images = result.get("images") or []
    if images and isinstance(images[0], dict) and images[0].get("url"):
        return str(images[0]["url"])
    image = result.get("image")
    if isinstance(image, dict) and image.get("url"):
        return str(image["url"])
    raise RuntimeError(f"No image URL in fal.ai response keys: {sorted(result.keys())}")


def _download_url(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    with urllib.request.urlopen(url, timeout=60) as resp:
        tmp.write_bytes(resp.read())
    tmp.replace(dest)


def _require_fal_client() -> Any:
    if not os.environ.get("FAL_KEY"):
        print("ERROR: FAL_KEY environment variable is not set", file=sys.stderr)
        sys.exit(2)
    try:
        import fal_client  # type: ignore[import-not-found]
    except ImportError:
        print("ERROR: fal-client missing; run via `uv run`", file=sys.stderr)
        sys.exit(2)
    return fal_client


def _poll_one(store: JobStore, fal_client: Any, job: Job, timeout_s: float, interval_s: float) -> Job:
    if not job.request_id:
        store.mark_status(job.key, "failed", "Missing request_id")
        return store.get(job.key)  # type: ignore[return-value]

    deadline = time.monotonic() + timeout_s
    while True:
        status_obj = fal_client.status(job.model, job.request_id, with_logs=False)
        cls_name = type(status_obj).__name__
        if cls_name == "Completed":
            result = fal_client.result(job.model, job.request_id)
            url = _extract_image_url(result)
            cache_dest = store.cache_file_for(job.key, ".png")
            _download_url(url, cache_dest)
            store.mark_done(job.key, cache_dest)
            _copy_if_requested(cache_dest, job.out_path)
            return store.get(job.key)  # type: ignore[return-value]
        if cls_name == "InProgress":
            store.mark_status(job.key, "in_progress")
        elif cls_name == "Queued":
            store.mark_status(job.key, "queued")

        if time.monotonic() >= deadline:
            return store.get(job.key)  # type: ignore[return-value]
        time.sleep(interval_s)


def _emit(data: Any, as_json: bool) -> None:
    if as_json:
        print(json.dumps(data, indent=2))
        return
    if isinstance(data, dict):
        for k, v in data.items():
            print(f"{k}: {v}")
    else:
        print(data)


def cmd_generate(args: argparse.Namespace) -> int:
    boxes = [parse_box(b) for b in args.box]
    has_refs = bool(args.ref)
    try:
        model, cost_est = resolve_tier_model(args.tier, args.size, has_refs, bool(boxes))
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    width, height = SIZE_MAP[args.size]
    key = make_job_key(
        model=model,
        prompt=args.prompt,
        size=args.size,
        seed=args.seed,
        refs=args.ref,
        boxes=boxes,
    )
    payload: dict[str, Any] = {
        "prompt": args.prompt,
        "image_size": {"width": width, "height": height},
    }
    if args.seed is not None:
        payload["seed"] = args.seed
    if boxes:
        payload["bounding_boxes"] = boxes

    store = JobStore(Path(args.db))
    try:
        existing = store.get(key)
        if args.dry_run:
            info = {
                "dry_run": True,
                "tier": args.tier,
                "mode": "edit-image" if has_refs else "text-to-image",
                "key": key,
                "model": model,
                "cost_est_usd": cost_est,
                "existing_status": existing.status if existing else None,
                "payload": payload,
                "refs": args.ref,
            }
            _emit(info, args.json)
            return 0

        if existing and existing.status == "done" and existing.cache_path and Path(existing.cache_path).is_file():
            dest = _copy_if_requested(Path(existing.cache_path), args.out)
            _emit({"key": key, "status": "done", "cached": True, "path": str(dest), "cost_est_usd": 0.0}, args.json)
            return 0

        if existing and existing.status == "unknown" and not args.force:
            print(
                f"ERROR: job {key[:12]} has status='unknown' (network dropped during submit). "
                "Verify in fal.ai dashboard, then retry with --force if safe.",
                file=sys.stderr,
            )
            return 2

        fal_client = _require_fal_client()

        if existing and existing.status in ("queued", "in_progress") and existing.request_id:
            if not args.wait:
                _emit({"key": key, "status": existing.status, "request_id": existing.request_id, "resumed": True}, args.json)
                return 0
            done = _poll_one(store, fal_client, existing, args.timeout, args.interval)
            _emit({"key": done.key, "status": done.status, "path": done.out_path or done.cache_path}, args.json)
            return 0 if done.status == "done" else 1

        if args.ref:
            uploaded = []
            for ref in args.ref:
                p = Path(ref)
                uploaded.append(fal_client.upload_file(str(p)) if p.is_file() else ref)
            payload["image_urls"] = uploaded

        store.upsert_submitting(
            key=key,
            model=model,
            prompt=args.prompt,
            size=args.size,
            seed=args.seed,
            refs=args.ref,
            boxes=boxes,
            out_path=args.out,
            cost_est=cost_est,
        )
        try:
            handle = fal_client.submit(model, arguments=payload)
        except Exception as exc:
            # Mark unknown so a dropped POST never silently double-bills on retry.
            store.mark_status(key, "unknown", str(exc))
            print(f"ERROR: submit outcome unknown for {key[:12]}: {exc}", file=sys.stderr)
            return 2

        store.mark_queued(
            key,
            request_id=handle.request_id,
            status_url=getattr(handle, "status_url", None),
            response_url=getattr(handle, "response_url", None),
        )
        if not args.wait:
            _emit({"key": key, "status": "queued", "request_id": handle.request_id, "cost_est_usd": cost_est}, args.json)
            return 0

        job = store.get(key)
        assert job is not None
        done = _poll_one(store, fal_client, job, args.timeout, args.interval)
        _emit({"key": done.key, "status": done.status, "path": done.out_path or done.cache_path, "cost_est_usd": done.cost_est}, args.json)
        return 0 if done.status == "done" else 1
    finally:
        store.close()


def cmd_poll(args: argparse.Namespace) -> int:
    store = JobStore(Path(args.db))
    try:
        if args.key:
            j = store.get(args.key)
            jobs = [j] if j else []
        else:
            jobs = store.pending_jobs()
        if not jobs:
            _emit({"polled": 0, "jobs": []}, args.json)
            return 0
        fal_client = _require_fal_client()
        results = []
        for job in jobs:
            try:
                updated = _poll_one(store, fal_client, job, args.timeout, args.interval)
            except Exception as exc:
                store.mark_status(job.key, "failed", str(exc))
                updated = store.get(job.key)
            assert updated is not None
            results.append({"key": updated.key[:12], "status": updated.status, "path": updated.out_path or updated.cache_path})
        _emit({"polled": len(results), "jobs": results}, args.json)
        return 0
    finally:
        store.close()


def cmd_list(args: argparse.Namespace) -> int:
    store = JobStore(Path(args.db))
    try:
        jobs = store.list_jobs(args.status)
        if args.json:
            print(json.dumps([j.__dict__ for j in jobs], indent=2))
            return 0
        if not jobs:
            print("(no jobs)")
            return 0
        for j in jobs:
            print(f"{j.key[:12]}  {j.status:<11}  ${j.cost_est:.4f}  {j.size:<5}  {j.out_path or j.cache_path or '-'}")
        return 0
    finally:
        store.close()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="jxe-image-gen", description="Crash-safe async FLUX 3 Image Klein CLI (fal.ai).")
    p.add_argument("--db", default=str(DEFAULT_DB_PATH), help="SQLite ledger path (default: ~/.cache/jxe-images/jobs.db)")
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="Generate or edit an image (resumes queued / uses cache)")
    g.add_argument("--prompt", required=True)
    g.add_argument("--out", default=None, help="Output file path to copy finished PNG into")
    tier_grp = g.add_mutually_exclusive_group()
    tier_grp.add_argument("--low", dest="tier", action="store_const", const="low", help="Fast drafts/backgrounds (fal-ai/flux/schnell; no --box/--ref)")
    tier_grp.add_argument("--medium", dest="tier", action="store_const", const="medium", help="Default workhorse (FLUX 3 Klein; text-to-image / edit-image)")
    tier_grp.add_argument("--high", dest="tier", action="store_const", const="high", help="FLUX 3.1 Fast (currently disabled)")
    g.set_defaults(tier="medium")
    g.add_argument("--size", choices=list(SIZE_MAP.keys()), default="1k")
    g.add_argument("--seed", type=int, default=None)
    g.add_argument("--ref", action="append", default=[], help="Reference image path or URL (repeatable, up to 10)")
    g.add_argument("--box", action="append", default=[], help="Bounding box 'id:ymin,xmin,ymax,xmax' (0..1000)")
    g.add_argument("--wait", action=argparse.BooleanOptionalAction, default=True, help="Wait/poll until complete (default: true)")
    g.add_argument("--timeout", type=float, default=120.0)
    g.add_argument("--interval", type=float, default=2.0)
    g.add_argument("--dry-run", action="store_true", help="Validate payload, estimate cost, and check cache without API call")
    g.add_argument("--force", action="store_true", help="Allow resubmitting a job marked 'unknown'")
    g.add_argument("--json", action="store_true")
    g.set_defaults(func=cmd_generate)

    pl = sub.add_parser("poll", help="Resume polling queued/in_progress jobs")
    pl.add_argument("--key", default=None)
    pl.add_argument("--timeout", type=float, default=120.0)
    pl.add_argument("--interval", type=float, default=2.0)
    pl.add_argument("--json", action="store_true")
    pl.set_defaults(func=cmd_poll)

    ls = sub.add_parser("list", help="List jobs in SQLite ledger")
    ls.add_argument("--status", default=None)
    ls.add_argument("--json", action="store_true")
    ls.set_defaults(func=cmd_list)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
