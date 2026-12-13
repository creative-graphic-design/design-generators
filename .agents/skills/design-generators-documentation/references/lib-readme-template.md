# <package-name>

<!-- Badge format: label-only alt text, `+` for spaces, no percent-encoding of unreserved URI characters (e.g., use `-` instead of `%2D`), and canonical query order (`label`, `message`, `color`, `style`, `logo`, `logoColor`). `scripts/check_readme_badges.py` validates these rules. -->

![package](https://img.shields.io/static/v1?label=package&message=<package-name>&color=blue&style=flat-square)
![license](https://img.shields.io/static/v1?label=license&message=Apache-2.0&color=green&style=flat-square&logo=apache&logoColor=white)
![python](https://img.shields.io/static/v1?label=python&message=%3E%3D3.11&color=blue&style=flat-square&logo=python&logoColor=white)
![runtime](https://img.shields.io/static/v1?label=runtime&message=torch&color=informational&style=flat-square)
[![docs](https://img.shields.io/static/v1?label=docs&message=online&color=brightgreen&style=flat-square&logo=readthedocs&logoColor=white)](https://creative-graphic-design.github.io/design-generators/)

`<package-name>` provides shared utilities for [design-generators](https://github.com/creative-graphic-design/design-generators) packages. Explain what lives here and what stays in individual model packages.

## Install

Install directly from this repository with pip's direct-reference subdirectory form.

```bash
pip install "<package-name> @ git+https://github.com/creative-graphic-design/design-generators.git#subdirectory=lib/<package-name>"
```

For local development in a checkout, use uv workspace commands.

```bash
uv sync --package <package-name>
```

## API

Show the primary public entry points with runnable examples.

```bash
uv run --package <package-name> python
```

```python
# Minimal usage example of the public API.
```

## Scope

<!-- Use `## Scope` (or `## Design Rules` for core schema contracts) to state package boundaries. -->

- Keep reusable utilities here only when more than one package needs them or a shared public contract is required.
- Keep model-specific logic in `models/*`.

## Pointers

- [Documentation site](https://creative-graphic-design.github.io/design-generators/)
- [API reference](https://creative-graphic-design.github.io/design-generators/#libraries) (package page: `api/libraries/<package-name>/`)
