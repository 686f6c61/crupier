# Contributing to Crupier

Thanks for helping make Crupier reliable for real AI projects. Keep changes small,
reviewable, and backed by tests or documented manual verification.

## Development Setup

Use Python 3.11 or newer:

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip "setuptools>=84.1.0" wheel
python -m pip install -e '.[dev]'
python -m pytest
```

Run the offline SDK example before changing public onboarding behavior:

```bash
python examples/sdk_dry_run.py
```

## Provider Keys

Never commit provider keys, prompts, responses, customer data, traces, or local
`.crupier/` artifacts. Use environment variables or a local `.env` file ignored
by git:

```bash
OPENAI_API_KEY=
ANTHROPIC_API_KEY=
GOOGLE_API_KEY=
GEMINI_API_KEY=
INFERENCE_API_KEY=
OLLAMA_API_KEY=
OLLAMA_HOST=https://ollama.com/api
```

Use real provider checks only when keys are intentionally loaded:

```bash
crupier --env-file .env release check --verify-providers --provider openai --provider anthropic --provider google --provider ollama --provider inference
```

For changes to routing, role execution, tools, or multimodal behavior, run the public end-to-end matrix as well:

```bash
env -u OPENAI_API_KEY -u ANTHROPIC_API_KEY \
  -u GOOGLE_API_KEY -u GEMINI_API_KEY \
  -u OLLAMA_API_KEY -u OLLAMA_HOST \
  python examples/live_routing_validation.py --real --project . --write-report
```

The command must finish with every selected case passing. Keep the generated `.crupier/evals/` report local; summarize only sanitized routing evidence in public changes.

For changes to operation classification, embeddings, reranking, audio, images, Python compatibility, or the HTTP server, run the operations matrix against an ignored local project containing executable models for every required model kind:

```bash
python examples/live_operations_validation.py \
  --real --project . --write-report
```

The command must finish with `7/7` cases passing. Its report is local evidence only and must never be committed.

`--env-file` loads missing variables only; exported shell or CI variables keep precedence.

## Pull Request Checklist

Before opening a PR, run:

```bash
python -m pytest -q
python -m pytest -q --cov=crupier --cov-report=term --cov-fail-under=95
python -m ruff check src tests examples
python -m mypy src/crupier
python -m pip_audit --skip-editable --progress-spinner off
crupier release check
```

For release-facing changes, also run:

```bash
crupier release check --strict-public
crupier release check --strict-public --verify-project-urls --check-pypi-name --allow-existing-pypi-project
```

`--strict-public` fails if real public `[project.urls]` are missing.
Use the combined `--verify-project-urls --check-pypi-name` gate before publishing so package metadata
links are reachable and first-upload package-name availability is checked against PyPI.
Do not bypass those checks for a public PyPI upload.

## Public Onboarding

Update `README.md`, `CHANGELOG.md`, package metadata, and examples whenever behavior changes.
Public examples must be executable without secrets unless they are explicitly marked as real-provider checks.

## Public Repository Settings

Before changing repository visibility to public, keep the public surface focused:

- Issues enabled; wiki and projects disabled unless there is an active maintainer workflow for them.
- GitHub topics set for AI, agents, LLM routing, orchestration, and Python discoverability.
- Pull requests merged with squash commits and head branches deleted after merge.
- GitHub dependency alerts and private vulnerability reporting enabled.
- No `.github/dependabot.yml`; automated dependency-update pull requests are intentionally disabled.
- Protect `main` after the final single release commit is accepted: require the CI workflow, require pull-request review for public changes, and disallow force pushes.
- Private vulnerability reporting enabled once GitHub exposes it for the public repository.
- Secret scanning and push protection enabled once available for the repository visibility/account.

After the visibility change, rerun:

```bash
crupier release check --strict-public --verify-project-urls --check-pypi-name --allow-existing-pypi-project
crupier release check --strict-public --verify-providers --provider openai --provider anthropic --provider google --provider ollama --provider inference
```

Publish `0.6.1` from a GitHub Release tagged `v0.6.1` or `0.6.1` only after
PyPI trusted publishing is configured for this repository and the `pypi`
environment. The publish workflow checks the release tag against the package
version before building or uploading distributions. Manual workflow dispatch
must provide `version=0.6.1` and `confirm_publish=true`; use it only to retry an
intentional release operation.
The workflow accepts the existing PyPI project for maintenance releases after
the first upload has established ownership.

## Release Discipline

Crupier public releases use final numeric versions such as `0.6.1`. Do not
publish non-final, development, or local build versions unless the release
policy is intentionally changed.

## Dependency Update Process

Dependabot and Renovate pull requests remain disabled by repository policy. The
scheduled `dependency-audit` job in `.github/workflows/ci.yml` is the equivalent
weekly update channel: every Monday it resolves both the declared direct minimum
versions and the latest compatible versions from `.[all]` and the reproducible
`.[dev]` environment, which includes every published optional dependency needed
by tests, type checking and auditing. The job runs the full suite and `pip-audit`, and uploads
`dependency-versions-minimum.json` and `dependency-versions-latest.json` as the
resolved component inventory together with CycloneDX SBOM evidence. Maintainers
review failures and available upgrades from that run, update bounds in a focused
pull request, and can reproduce the gate at any time with `workflow_dispatch`.
GitHub may disable scheduled workflows after 60 days without repository activity,
so maintainers also verify that the weekly run remains active during dependency
review.
