"""Minimal UNIX CLI for fal.ai (default) and NVIDIA NIM (--nvidia) image generation.

Commands:
  generate  Submit a new image/edit job (resumes queued or returns cached hit)
  poll      Resume polling queued/in_progress jobs in SQLite ledger
  list      Show recorded jobs
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import mimetypes
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import httpx

from .config import (
    ASPECT_RATIOS,
    DEFAULT_INTERVAL_S,
    DEFAULT_TIMEOUT_S,
    DIM_MULTIPLE,
    DOWNLOAD_TIMEOUT_S,
    MAX_BOXES,
    MAX_DIM,
    MAX_REFS,
    MIN_DIM,
    NVIDIA_ENDPOINTS,
    NVIDIA_LOW_STEPS,
    SIZE_MAP,
    TIERS,
)
from .store import DEFAULT_DB_PATH, Job, JobStore, make_job_key


def dimensions_for_aspect(size: str, aspect_ratio: str) -> tuple[int, int]:
    """Compute (width, height) matching tier pixel area, rounded to DIM_MULTIPLE."""
    base = SIZE_MAP[size][0]
    rw, rh = (int(x) for x in aspect_ratio.split(":"))
    area = base * base
    w = max(MIN_DIM, min(MAX_DIM, round(math.sqrt(area * rw / rh) / DIM_MULTIPLE) * DIM_MULTIPLE))
    h = max(MIN_DIM, min(MAX_DIM, round(math.sqrt(area * rh / rw) / DIM_MULTIPLE) * DIM_MULTIPLE))
    return w, h


def resolve_tier_model(
    tier: str,
    size: str,
    has_refs: bool,
    has_boxes: bool = False,
    has_seed: bool = False,
    aspect_ratio: str | None = None,
    provider: str = "fal",
) -> tuple[str, float]:
    cfg = TIERS[tier]
    if not cfg["enabled"]:
        raise RuntimeError(f"Tier '--{tier}' is currently disabled")
    if not aspect_ratio or aspect_ratio not in ASPECT_RATIOS:
        opts = ", ".join(ASPECT_RATIOS)
        raise RuntimeError(f"Missing/invalid --aspect-ratio. Choose one of: {opts}")
    if aspect_ratio == "auto" and not has_refs:
        raise RuntimeError("--aspect-ratio auto requires --ref; specify an explicit ratio")
    if size not in cfg["allowed_sizes"]:
        allowed = ", ".join(cfg["allowed_sizes"])
        raise RuntimeError(f"Tier '--{tier}' only allows size(s): {allowed}")
    if provider == "nvidia":
        endpoint = NVIDIA_ENDPOINTS.get(tier)
        if not endpoint:
            raise RuntimeError(f"Tier '--{tier}' is not available on --nvidia; use fal.ai (omit --nvidia)")
        if (has_refs or has_boxes) and tier == "low":
            raise RuntimeError("Tier '--low' (flux.2-klein-4b) does not support --box/--ref; use --medium")
        return endpoint, 0.0
    if (has_refs or has_boxes) and not cfg["edit_image"]:
        raise RuntimeError(f"Tier '--{tier}' ({cfg['text_to_image']}) does not support --box/--ref; use --medium")
    if has_seed and tier == "high":
        raise RuntimeError("Tier '--high' (flux-3.1/fast) does not support --seed")
    # fal.ai supports bounding_boxes on text-to-image too; edit-image requires image_urls (--ref).
    model = cfg["edit_image"] if has_refs else cfg["text_to_image"]
    return str(model), float(cfg["prices_usd"][size])


def estimate_cost(size: str, tier: str = "medium") -> float:
    return float(TIERS[tier]["prices_usd"][size])


def parse_box(raw: str) -> dict[str, Any]:
    """Parse 'label:ymin,xmin,ymax,xmax[:description]' with coords on 0..1000 grid."""
    parts = raw.split(":", 2)
    if len(parts) < 2:
        raise ValueError(f"Invalid --box '{raw}': expected 'label:ymin,xmin,ymax,xmax[:description]'")
    label = parts[0].strip()
    if not label:
        raise ValueError(f"Invalid --box '{raw}': empty label")
    coords = [p.strip() for p in parts[1].split(",")]
    if len(coords) != 4:
        raise ValueError(f"Invalid --box '{raw}': expected 4 coordinates")
    ymin, xmin, ymax, xmax = (int(p) for p in coords)
    for v in (ymin, xmin, ymax, xmax):
        if not (0 <= v <= 1000):
            raise ValueError(f"Invalid --box '{raw}': coordinates must be 0..1000")
    if ymin >= ymax or xmin >= xmax:
        raise ValueError(f"Invalid --box '{raw}': require ymin < ymax and xmin < xmax")
    desc = parts[2].strip() if len(parts) == 3 and parts[2].strip() else label
    return {
        "label": label,
        "description": desc,
        "box": {
            "x_min": round(xmin / 1000, 4),
            "y_min": round(ymin / 1000, 4),
            "x_max": round(xmax / 1000, 4),
            "y_max": round(ymax / 1000, 4),
        },
    }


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
    resp = httpx.get(url, timeout=DOWNLOAD_TIMEOUT_S, follow_redirects=True)
    resp.raise_for_status()
    tmp.write_bytes(resp.content)
    tmp.replace(dest)


def _file_to_data_uri(ref: str) -> str:
    p = Path(ref)
    if not p.is_file():
        return ref
    mime = mimetypes.guess_type(p.name)[0] or "image/png"
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _extract_nvidia_image_bytes(result: dict[str, Any]) -> bytes:
    artifacts = result.get("artifacts")
    if isinstance(artifacts, list) and artifacts and isinstance(artifacts[0], dict) and artifacts[0].get("base64"):
        return base64.b64decode(artifacts[0]["base64"])
    data = result.get("data")
    if isinstance(data, list) and data and isinstance(data[0], dict) and data[0].get("b64_json"):
        return base64.b64decode(data[0]["b64_json"])
    img = result.get("image")
    if isinstance(img, str) and img:
        return base64.b64decode(img.split(",", 1)[-1])
    raise RuntimeError(f"No image data in NVIDIA NIM response keys: {sorted(result.keys())}")


def _require_nvidia_key() -> str:
    api_key = os.environ.get("NVIDIA_API_KEY")
    if not api_key:
        print("ERROR: NVIDIA_API_KEY environment variable is not set", file=sys.stderr)
        sys.exit(2)
    return api_key


def _nvidia_post(endpoint: str, payload: dict[str, Any], timeout_s: float, api_key: str) -> dict[str, Any]:
    try:
        resp = httpx.post(
            endpoint,
            json=payload,
            headers={"Authorization": f"Bearer {api_key}", "Accept": "application/json"},
            timeout=timeout_s,
        )
        resp.raise_for_status()
        return resp.json()
    except httpx.HTTPStatusError as exc:
        detail = exc.response.text[:500]
        raise RuntimeError(f"NVIDIA NIM HTTP {exc.response.status_code}: {detail}") from exc


def _build_nvidia_payload(
    tier: str,
    prompt: str,
    size: str,
    aspect_ratio: str,
    seed: int | None,
    boxes: list[dict[str, Any]],
) -> dict[str, Any]:
    payload: dict[str, Any] = {"prompt": prompt}
    if aspect_ratio != "auto":
        width, height = dimensions_for_aspect(size, aspect_ratio)
        payload["width"] = width
        payload["height"] = height
    if tier == "low":
        payload["steps"] = NVIDIA_LOW_STEPS
    if seed is not None:
        payload["seed"] = seed
    if boxes:
        # shortcut: NIM flux-3-image-klein uses 0..1000 [ymin,xmin,ymax,xmax]; verify live with NVIDIA_API_KEY.
        payload["bounding_boxes"] = [
            {
                "label": b["label"],
                "box": [
                    round(b["box"]["y_min"] * 1000),
                    round(b["box"]["x_min"] * 1000),
                    round(b["box"]["y_max"] * 1000),
                    round(b["box"]["x_max"] * 1000),
                ],
            }
            for b in boxes
        ]
    return payload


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
    if len(args.ref) > MAX_REFS:
        print(f"ERROR: at most {MAX_REFS} --ref images allowed", file=sys.stderr)
        return 2
    if len(args.box) > MAX_BOXES:
        print(f"ERROR: at most {MAX_BOXES} --box entries allowed", file=sys.stderr)
        return 2
    boxes = [parse_box(b) for b in args.box]
    has_refs = bool(args.ref)
    provider = "nvidia" if args.nvidia else "fal"
    try:
        model, cost_est = resolve_tier_model(
            args.tier,
            args.size,
            has_refs,
            bool(boxes),
            args.seed is not None,
            args.aspect_ratio,
            provider,
        )
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    key = make_job_key(
        model=model,
        prompt=args.prompt,
        size=args.size,
        aspect_ratio=args.aspect_ratio,
        seed=args.seed,
        refs=args.ref,
        boxes=boxes,
    )
    if provider == "nvidia":
        payload = _build_nvidia_payload(args.tier, args.prompt, args.size, args.aspect_ratio, args.seed, boxes)
    else:
        payload = {"prompt": args.prompt}
        if args.tier == "high":
            # OpenAPI: flux-3.1/fast takes resolution + aspect_ratio + output_format (defaults to jpeg), no seed/image_size.
            payload["resolution"] = args.size
            payload["aspect_ratio"] = args.aspect_ratio
            payload["output_format"] = "png"
        else:
            if args.aspect_ratio != "auto":
                width, height = dimensions_for_aspect(args.size, args.aspect_ratio)
                payload["image_size"] = {"width": width, "height": height}
            if args.tier in ("low", "medium"):
                payload["output_format"] = "png"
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
                "provider": provider,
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

        if provider == "nvidia":
            # Check key before upsert_submitting so a missing key never leaves a ghost row.
            api_key = _require_nvidia_key()
            if args.ref:
                payload["image"] = [_file_to_data_uri(r) for r in args.ref]
            store.upsert_submitting(
                key=key,
                model=model,
                prompt=args.prompt,
                size=args.size,
                seed=args.seed,
                refs=args.ref,
                boxes=boxes,
                out_path=args.out,
                cost_est=0.0,
            )
            try:
                result = _nvidia_post(model, payload, args.timeout, api_key)
                img_bytes = _extract_nvidia_image_bytes(result)
            except Exception as exc:
                store.mark_status(key, "failed", str(exc))
                print(f"ERROR: NVIDIA NIM request failed for {key[:12]}: {exc}", file=sys.stderr)
                return 1
            cache_dest = store.cache_file_for(key, ".png")
            tmp = cache_dest.with_suffix(".png.tmp")
            tmp.write_bytes(img_bytes)
            tmp.replace(cache_dest)
            store.mark_done(key, cache_dest)
            dest = _copy_if_requested(cache_dest, args.out)
            _emit({"key": key, "status": "done", "provider": "nvidia", "path": str(dest), "cost_est_usd": 0.0}, args.json)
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
    p = argparse.ArgumentParser(prog="jxe-image-gen", description="Crash-safe async CLI for fal.ai and NVIDIA NIM.")
    p.add_argument("--db", default=str(DEFAULT_DB_PATH), help="SQLite ledger path (default: ~/.cache/jxe-images/jobs.db)")
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="Generate or edit an image (resumes queued / uses cache)")
    g.add_argument("--prompt", required=True)
    g.add_argument("--out", default=None, help="Output file path to copy finished PNG into")
    tier_grp = g.add_mutually_exclusive_group()
    tier_grp.add_argument("--low", dest="tier", action="store_const", const="low", help="Fast drafts (FLUX.2 Klein 4B; 1k only, no --box/--ref)")
    tier_grp.add_argument("--medium", dest="tier", action="store_const", const="medium", help="Default workhorse (FLUX 3 Klein; text-to-image / edit-image)")
    tier_grp.add_argument("--high", dest="tier", action="store_const", const="high", help="Final keepers / hands / micro-text (FLUX 3.1 Fast; 1k/2k/4k)")
    g.set_defaults(tier="medium")
    g.add_argument("--nvidia", action="store_true", help="Route through NVIDIA NIM (NVIDIA_API_KEY; --low/--medium only, prototyping terms)")
    g.add_argument("--size", choices=list(SIZE_MAP.keys()), default="1k")
    g.add_argument("--aspect-ratio", default=None, help=f"Required (no default): {', '.join(ASPECT_RATIOS)}")
    g.add_argument("--seed", type=int, default=None)
    g.add_argument("--ref", action="append", default=[], help="Reference image path or URL (repeatable, up to 10)")
    g.add_argument("--box", action="append", default=[], help="Bounding box 'label:ymin,xmin,ymax,xmax[:description]' (0..1000)")
    g.add_argument("--wait", action=argparse.BooleanOptionalAction, default=True, help="Wait/poll until complete (default: true)")
    g.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S)
    g.add_argument("--interval", type=float, default=DEFAULT_INTERVAL_S)
    g.add_argument("--dry-run", action="store_true", help="Validate payload, estimate cost, and check cache without API call")
    g.add_argument("--force", action="store_true", help="Allow resubmitting a job marked 'unknown'")
    g.add_argument("--json", action="store_true")
    g.set_defaults(func=cmd_generate)

    pl = sub.add_parser("poll", help="Resume polling queued/in_progress jobs")
    pl.add_argument("--key", default=None)
    pl.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S)
    pl.add_argument("--interval", type=float, default=DEFAULT_INTERVAL_S)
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
