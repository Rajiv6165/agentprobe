# Contributing to AgentProbe

Thank you for your interest in contributing to AgentProbe!

## Monorepo Layout

- `packages/sdk`: The core Python instrumentation SDK (`agentprobe`).
- `services/api`: The FastAPI backend service and PostgreSQL database migrations.
- `examples/demo_agent`: The reference customer support agent demonstrating end-to-end tracing.

## Development Workflow

1. **Virtual Environment (Required)**: Always develop inside a project virtual environment so external system-wide `pytest11` plugins cannot interfere with plugin autoloading.
   - **Linux / macOS (bash/zsh)**:
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     python -m pip install --upgrade pip
     pip install -e "packages/sdk[dev]"
     pip install -e "services/api[dev]"
     ```
   - **Windows (PowerShell)**:
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     python -m pip install --upgrade pip
     pip install -e "packages/sdk[dev]"
     pip install -e "services/api[dev]"
     ```
   - **Windows (cmd.exe)**:
     ```cmd
     python -m venv .venv
     .venv\Scripts\activate.bat
     python -m pip install --upgrade pip
     pip install -e "packages/sdk[dev]"
     pip install -e "services/api[dev]"
     ```
   If you must run outside a clean virtual environment where an unrelated third-party `pytest11` plugin is broken, opt in explicitly with `AGENTPROBE_DISABLE_AUTOLOAD=1`.

2. **Database Migrations & Local Stack Smoke Test**:
   ```bash
   python tasks.py migrate
   python tasks.py smoke    # builds & verifies postgres + api via docker compose, then tears down
   ```

3. **Running Tests**:
   ```bash
   python tasks.py test
   ```
   Both the SDK and API test suites maintain 90%+ coverage.

4. **Linting and Typing**:
   ```bash
   make lint
   ```
   Code formatting is enforced via `ruff` and strict type annotations via `mypy`.

## Pull Request Guidelines

- Ensure all new features or bug fixes include corresponding unit and integration tests.
- Verify `make lint` and `make test` pass cleanly before submitting.

