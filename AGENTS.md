# Repository Guidelines

This repository provides a Docker-based experimental workspace for GPU/Jetson development. Keep experiments inside the mounted workspace and document additions clearly.

## Project Structure & Module Organization

- `workspace/` — primary source code and notebooks, mounted at `/workspace`. Entry points should live here.
- `data/` — experiment inputs and generated datasets, mounted at `/data`.
- `docker/` — image definition (`Dockerfile`) and Python dependencies (`requirements.txt`).
- `scripts/` — operational shell scripts for container lifecycle.
- Root-level `status.sh` and `stop.sh` are convenience wrappers.

## Build, Test, and Development Commands

- `./scripts/up.sh` — build/start the `dev` service and open its shell.
- `./scripts/enter.sh` — attach to a running container.
- `./scripts/logs.sh` — follow container logs.
- `./scripts/rebuild.sh` — recreate the container after Dockerfile or dependency changes.
- `./scripts/status.sh` — show Compose and Docker disk status.
- `./scripts/stop.sh` or `./stop.sh` — stop the Compose stack.

The image exposes CUDA through NVIDIA Container Toolkit; it currently installs NumPy and OpenCV.

## Coding Style & Naming Conventions

- Use Python 3, four-space indentation, `snake_case` functions/variables, and `PascalCase` classes.
- Keep scripts POSIX-compatible Bash, set `set -e`, and use lowercase `snake_case.sh` names.
- Organize experimental code by purpose, for example `workspace/src/`, `workspace/notebooks/`, and `workspace/tests/`.
- Avoid committing large binary outputs or local secrets.

## Testing Guidelines

There is no automated test suite yet. Add Python tests under `workspace/tests/` using the `test_*.py` naming convention and pytest. Before expanding dependencies, update `docker/requirements.txt`, rebuild the container, and run tests from `/workspace`. For simple checks, use `python -m pytest workspace/tests`.

## Commit & Pull Request Guidelines

No Git history or commit convention is available. Use concise imperative subjects such as `Add preprocessing utility` or `Fix dataset path`. Pull requests should describe the motivation and changes, list commands executed, mention required GPU/runtime setup, and link related issues. Include sample outputs or screenshots when behavior or results change.

## Security & Configuration Tips

- `.env` may contain machine-specific `USER_ID` and `GROUP_ID` values; do not commit credentials.
- Review volume mounts in `compose.yaml` before adding host paths.
- Do not expose unnecessary devices or run untrusted code in this privileged GPU environment.
