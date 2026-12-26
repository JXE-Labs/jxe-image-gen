# AGENTS.md — `jxe-image-gen`

Crash-safe async CLI for **fal.ai** (default) and **Cloudflare Workers AI** (`--cf`, `--low` only) (`uv`, Python 3.14, stdlib `sqlite3` WAL ledger).

## Rules

- Always run via `uv run` inside this repo (or `uv run --directory <path-to-jxe-image-gen>`).
- Never hardcode, print, or commit `FAL_KEY`, `CLOUDFLARE_ACCOUNT_ID`, or `CLOUDFLARE_API_TOKEN` (copy `.env.sample` → `.env`, untracked; auto-loaded from `./.env` or package-root `.env` — shell env overrides).
- Always draft at `--size 1k` (`$0.005` on `--low`, `$0.009` on `--medium`); promote **only approved winners** to `1.5k` (`$0.011`) or `2k` (`$0.014`). Never draft at `4k`.
- Always pass `--aspect-ratio` explicitly (**no default** — exit `2` if omitted; valid: `auto` with fal.ai `--ref` only, `21:9`, `2:1`, `16:9`, `3:2`, `7:5`, `4:3`, `5:4`, `1:1`, `4:5`, `3:4`, `5:7`, `2:3`, `9:16`, `1:2`).
- Run `--dry-run --json` first when verifying prompts, boxes, or cost without spending credits.
- Never blindly retry a job with `status='unknown'` (exit `2`) — check fal.ai dashboard first; only pass `--force` when confirmed unbilled.
- Never AI-generate before/after proof photos or fake clinical imagery.

## Model Tiers (no raw `--model` flag)

- `--low` → `fal-ai/flux-2/klein/4b` (locked to `1k` / 1MP, `$0.005`; text-to-image only — `--box`/`--ref` and other sizes blocked with exit `2`)
- `--medium` *(default)* → `blackforestlabs/flux-3/klein/text-to-image` (supports `--box` directly; auto-switches to `.../edit-image` when `--ref` is passed; sizes: `1k=$0.009`, `1.5k=$0.011`, `2k=$0.014`, `4k=$0.036`)
- `--high` → `blackforestlabs/flux-3.1/fast/text-to-image` (supports `--box`; auto-switches to `.../edit-image` when `--ref` is passed; sizes: `1k=$0.015`, `2k=$0.04`, `4k=$0.11`; **no** `1.5k`, **no** `--seed` — exit `2` if passed; outputs `png`)
- `--cf` *(optional provider flag; default is fal.ai)* → routes **`--low` only** (`@cf/black-forest-labs/flux-2-klein-4b`, 10k free Neurons/day ≈ 95 1K gens/day, `multipart/form-data`, supports `--seed` and local `--ref` up to 4 as `input_image_0..3`). Uses `CLOUDFLARE_ACCOUNT_ID` + `CLOUDFLARE_API_TOKEN`. **Blocks `--medium`, `--high`, `--box`, and `--aspect-ratio auto` (exit `2`, always pass an explicit ratio matching your ref).** Returns JPEG bytes; `--out` suffix auto-matches `.jpg`.

## When to Use Which Tier / Feature

| Need | Tier & Flags | Why |
|---|---|---|
| Throwaway composition / background test | `--low --size 1k` (`--cf --low` for ~95 free/day) | Cheapest (`$0.005` fal / `$0.00` free CF); `--cf` supports local `--ref` edits (up to 4). |
| Hero mood shots, packshots, lifestyle, drafts | `--medium --size 1k` | Default workhorse (`$0.009`); 2–3× cheaper than `--high`; supports `--seed`. |
| Exact subject placement on canvas | `--box "label:ymin,xmin,ymax,xmax[:description]"` | Soft spatial placement (Klein & 3.1 Fast). Reference `<label>` in prompt. |
| Restyle/relight existing SKU or multi-ref continuity | `--ref ./base.png` (up to 10) | Switches to `edit-image`; input refs `$0.00`. |
| Tiny packaging/label typography, hands holding SKU, final flagship hero | `--high --size 1k` (promote winner to `2k`) | Higher Elo, sharper micro-text, cleaner hands/contact shadows (no `--seed`). |

**fal.ai API scope:** `mask` and `web_grounding` do **not** exist on these 4 endpoints — do not pass or invent flags for them. For label-safe edits, use `--ref` + `--box` or composite the untouched cutout back in design tooling.

## Gauntlet Loop Refinement

Use a fresh-context critic loop before spending on `2k`/`4k` or `--high`:

1. **Draft at `1k`:** Run `--medium --size 1k` (with `--box` / `--ref` as needed) after `--dry-run --json`.
2. **Set binary bar:** Check **brand essence**, **composition/negative space**, **lighting/material realism**, **hands/anatomy** (if present), and **label/text legibility** (if present). Score each `WIN`/`FAIL` — never average a fatal defect.
3. **Critique fresh:** Inspect the saved PNG with a fresh-context critic (no builder excuses). Record the single worst `FAIL`.
4. **Fix one lever per round:**
   - Wrong framing/layout → adjust `--box` coordinates or `--aspect-ratio`.
   - Generic/wrong mood or surface → refine with `--medium --ref <draft.png> --aspect-ratio auto` (tighten prompt: material, lens, light direction).
   - Smudged micro-text, broken hands, or AI-glossy finish after 2 `--medium` tries → escalate **only that shot** to `--high --size 1k --ref <winner.png> --aspect-ratio auto` (keeps layout instead of re-rolling; `--high` has no `--seed`).
5. **Stop & promote:** Exit loop when all bars are `WIN`. Promote **only the approved winner** to `--size 2k` (same `--seed` on `--medium`, or `--ref <winner.png> --aspect-ratio auto` on `--high`; `4k` only if print/full-bleed hero demands it).

## Commands

```bash
# Offline check (no API key needed)
uv run jxe-image-gen generate \
  --prompt "minimal matte serum bottle on pale limestone, soft north daylight" \
  --size 1k \
  --aspect-ratio 16:9 \
  --box "sku:120,520,920,940:matte serum bottle" \
  --dry-run --json

# 0. Free daily draft/edit on Cloudflare Workers AI (auto-loads .env; ~95 free 1K/day)
uv run jxe-image-gen generate \
  --cf --low \
  --prompt "..." \
  --size 1k \
  --aspect-ratio 4:5 \
  --out ./draft-cf.jpg

# 1. Draft (default --medium, 1k = $0.009; --seed locks composition for A/B tweaks)
uv run jxe-image-gen generate \
  --prompt "..." \
  --size 1k \
  --aspect-ratio 4:5 \
  --seed 42 \
  --box "sku:120,520,920,940:matte serum bottle" \
  --out ./draft.png

# 2. Refine on Klein (auto edit-image via --ref; keeps layout)
uv run jxe-image-gen generate \
  --prompt "..." \
  --size 1k \
  --aspect-ratio auto \
  --ref ./draft.png \
  --out ./refined.png

# 3. Refine-high on 3.1 Fast (hands / micro-text / flagship finish; no --seed)
uv run jxe-image-gen generate \
  --high \
  --prompt "..." \
  --size 1k \
  --aspect-ratio auto \
  --ref ./draft.png \
  --out ./hero-final.png

# Async fire-and-forget, then poll later
uv run jxe-image-gen generate --prompt "..." --aspect-ratio 1:1 --no-wait
uv run jxe-image-gen poll
uv run jxe-image-gen list --status queued
```

## `--box` Coordinate Format

`label:ymin,xmin,ymax,xmax[:description]` on a normalized **`0..1000`** grid (`0,0` top-left, `1000,1000` bottom-right). CLI converts to fal.ai OpenAPI `BoundingBox`: `{"label": ..., "description": ..., "box": {"x_min": ..., "y_min": ..., "x_max": ..., "y_max": ...}}` (`0..1` floats; `description` defaults to `label` if omitted).
- Example: `sku:120,520,920,940:matte glass serum bottle` places `<sku>` on the right half (`top 12% → bottom 92%`, `left 52% → right 94%`), leaving the left half clear for headlines.

## State & Tests

- Config/constants: `src/jxe_image_gen/config.py` (endpoints, pricing, sizes, aspect ratios, `MAX_REFS=10`, `MAX_BOXES=32`).
- Transport: `fal-client` for fal.ai (default); `httpx` for `--cf` and image downloads.
- Ledger DB: `~/.cache/jxe-images/jobs.db` (override with `--db`).
- Image cache: `~/.cache/jxe-images/<sha256>.png`.
- All SQL lives in `src/jxe_image_gen/store.py` (parameterized `?` queries; no ORM/query builder).
- Verify offline: `uv run python -m unittest discover -s tests -v`.
