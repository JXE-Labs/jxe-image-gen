# jxe-image-gen

Crash-safe async CLI for **FLUX 3 Image Klein** via **fal.ai**, using `uv` (Python 3.14), `fal-client`, and a single stdlib `sqlite3` WAL ledger (`~/.cache/jxe-images/jobs.db`).

## Setup

```bash
uv sync
export FAL_KEY="..."
```

## Usage

```bash
# Offline validation + exact cost estimate (no API key needed)
uv run jxe-image-gen generate \
  --prompt "minimal matte serum bottle on pale limestone" \
  --size 1k \
  --box "sku:120,520,920,940" \
  --dry-run --json

# Generate (waits/polls; resumes existing queued job or returns cached PNG)
uv run jxe-image-gen generate \
  --prompt "minimal matte serum bottle on pale limestone" \
  --size 1k \
  --out ./hero.png

# Async fire-and-forget, then poll later
uv run jxe-image-gen generate --prompt "..." --no-wait
uv run jxe-image-gen poll
uv run jxe-image-gen list
```

## Crash Safety

- `request_id` is committed to SQLite **before** polling starts; crashing mid-poll resumes at `$0.00`.
- Dropped `POST` during submit marks `status='unknown'` and exits `2` (never blindly double-bills; pass `--force` to override).
- Completed outputs cache by `sha256(prompt, model, size, refs, boxes, seed)` under `~/.cache/jxe-images/`.
