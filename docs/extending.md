---
icon: lucide/git-branch
tags:
  - Conventions
  - Contributors
---

# Extending

To add behavior to `design-generators` or to the frameworks it builds on, install the released packages and subclass them. Do not copy their source trees. This keeps your change small enough to review, test, upgrade, and attribute. The guide applies to downstream projects, model ports, and AI coding agents.

Packages inside this repository must also follow [framework selection](conventions.md#choosing-a-model-framework) and [module naming](conventions.md#model-package-module-names). Downstream projects may opt in.

## Why This Guide

This repository wraps research models in public `transformers`-, `diffusers`-, and `pydantic-ai`-style interfaces. Those frameworks are large projects that release and change on their own schedule. If you copy their source trees, or a whole `design-generators` package, the real change becomes hard to find. Upgrades, license review, and tracking where the code came from usually break too.

## Anti-Pattern

Do not copy a full framework or repository source tree and edit files in place.

```text
my-project/
  transformers/
    pipelines/
      image_generation.py  # edited local copy
  design-generators/
    lib/laygen/
      src/laygen/pipelines.py  # edited local copy
```

This layout hides your actual change inside unrelated upstream files. It also makes security updates and dependency upgrades manual, because the copied code is no longer connected to the released package.

## Recommended Path

Install pinned released packages and extend only the public classes you need. For layout generation, prefer subclassing the shared pipeline, config, and model classes, and keep new behavior in your own module. This example subclasses the LayoutDM pipeline:

```python
from __future__ import annotations

from laygen.pipelines.pipeline_output import LayoutGenerationOutput
from layout_dm import LayoutDMPipeline


class MyLayoutPipeline(LayoutDMPipeline):
    """Small extension that keeps the upstream package installed normally."""

    def __call__(
        self,
        *,
        condition_type: str = "unconditional",
        batch_size: int = 1,
        generator=None,
    ) -> LayoutGenerationOutput:
        outputs = super().__call__(
            condition_type=condition_type,
            batch_size=batch_size,
            generator=generator,
        )
        return LayoutGenerationOutput(
            bbox=outputs.bbox,
            labels=outputs.labels,
            mask=outputs.mask,
            id2label=outputs.id2label,
            intermediates={"source": "my-layout-pipeline"},
        )
```

Keep package pins visible in `pyproject.toml`, `uv.lock`, `requirements.txt`, or the consuming project's equivalent lockfile. Keep subclass tests focused on the behavior you changed rather than re-testing the entire upstream framework.

## Last-Resort Internal Modifications

Copy internal code only when no upstream extension point is sufficient. Then:

1. Open or link an upstream issue or pull request that explains the missing extension point.
2. Copy only the smallest single module that must change, not a package tree.
3. Record the upstream package name, version, commit, file path, license, and local diff summary next to the copied module.
4. Add a test that fails if the copied module drifts from the documented upstream baseline without an explicit provenance update.

The [model-conversion skill](https://github.com/creative-graphic-design/design-generators/blob/main/.agents/skills/design-generators-model-conversion/SKILL.md) has the source and parity requirements for model ports. Parity means agreement with the original implementation.

## Repository Practice

`design-generators` depends on released `transformers`, `diffusers`, `huggingface_hub`, and related packages. Model packages expose public wrappers by subclassing or composing those APIs.

Generated model cards, README files, and docs should say plainly what the wrapper does and where the model comes from. They should not imply that copied framework trees are the supported way to integrate.

## AI Coding Agents

AI coding agents MUST keep their changes to frameworks and to this repository reviewable. Install pinned dependencies, add focused subclasses or adapter modules, and explain any new public interface in the PR. Do not paste a framework source tree, mutate vendored code, or silently replace dependency imports with local copies.
