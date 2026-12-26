setup:
    uv sync

test:
    uv run python -m unittest discover -s tests -v

list:
    uv run jxe-image-gen list

poll:
    uv run jxe-image-gen poll
