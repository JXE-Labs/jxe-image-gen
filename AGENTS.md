# AGENTS.md — `jxe-image-gen`

Crash-safe async CLI for **FLUX 3 Image Klein** via **fal.ai** (`uv`, Python 3.14, stdlib `sqlite3` WAL ledger).

## Rules

- Always run via `uv run` inside this repo (or `uv run --directory <path-to-jxe-image-gen>`).
- Never hardcode, print, or commit `FAL_KEY` (lives in untracked `.env` or shell env).
- Always draft at `--size 1k` (`$0.003` on `--low`, `$0.009` on `--medium`); promote **only approved winners** to `1.5k` (`$0.011`) or `2k` (`$0.014`). Never draft at `4k`.
- Run `--dry-run --json` first when verifying prompts, boxes, or cost without spending credits.
- Never blindly retry a job with `status='unknown'` (exit `2`) — check fal.ai dashboard first; only pass `--force` when confirmed unbilled.
- Never AI-generate before/after proof photos or fake clinical imagery.

## Model Tiers (no raw `--model` flag)

- `--low` → `fal-ai/flux/schnell` (locked to `1k` / 1MP, `$0.003`; text-to-image only — `--box`/`--ref` and other sizes blocked with exit `2`)
- `--medium` *(default)* → `blackforestlabs/flux-3/klein/text-to-image` (supports `--box` directly; auto-switches to `.../edit-image` when `--ref` is passed; sizes: `1k=$0.009`, `1.5k=$0.011`, `2k=$0.014`, `4k=$0.036`)
- `--high` → `blackforestlabs/flux-3.1/fast/{text-to-image,edit-image}` (**disabled**, exit `2`)

## Commands

```bash
# Offline check (no API key needed)
uv run jxe-image-gen generate \
  --prompt "minimal matte serum bottle on pale limestone, soft north daylight" \
  --size 1k \
  --box "sku:120,520,920,940" \
  --dry-run --json

# Generate (blocks/polls; returns cached PNG at $0.00 on repeat, resumes queued)
uv run jxe-image-gen generate \
  --prompt "..." \
  --size 1k \
  --seed 42 \
  --ref ./base-bottle.png \
  --box "sku:120,520,920,940" \
  --out ./hero.png

# Async fire-and-forget, then poll later
uv run jxe-image-gen generate --prompt "..." --no-wait
uv run jxe-image-gen poll
uv run jxe-image-gen list --status queued
```

## `--box` Coordinate Format

`id:ymin,xmin,ymax,xmax` on a normalized **`0..1000`** grid (`0,0` top-left, `1000,1000` bottom-right).
- Example: `sku:120,520,920,940` places `sku` on the right half (`top 12% → bottom 92%`, `left 52% → right 94%`), leaving the left half clear for headlines.

## State & Tests

- Ledger DB: `~/.cache/jxe-images/jobs.db` (override with `--db`).
- Image cache: `~/.cache/jxe-images/<sha256>.png`.
- All SQL lives in `src/jxe_image_gen/store.py` (parameterized `?` queries; no ORM/query builder).
- Verify offline: `uv run python -m unittest discover -s tests -v`.
