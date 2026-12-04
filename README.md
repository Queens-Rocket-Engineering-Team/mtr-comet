# mtr-comet
Combustion Optimization &amp; Motor Evaluation Tool

# Getting Started

To get started working on this project, [install uv using this guide](https://docs.astral.sh/uv/getting-started/installation/).

# Checks

Every pull request runs these as a GitHub Action, and they are required to pass before merging to `main`. Run them locally before pushing:

    uv sync
    uv run pytest
    uv run ruff check
    uv run ty check
    uv run lint-imports

# Units

See [docs/UNITS.md](docs/UNITS.md) for how units work in COMET.
