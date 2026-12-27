from __future__ import annotations

from pathlib import Path

import yaml


def test_docs_workflow_deploys_mkdocs_site_with_github_pages_actions() -> None:
    workflow_path = Path(".github/workflows/docs.yml")
    assert workflow_path.exists()

    workflow = yaml.safe_load(workflow_path.read_text(encoding="utf-8"))

    assert workflow["name"] == "Docs"
    assert workflow["permissions"]["contents"] == "read"
    assert workflow["permissions"]["pages"] == "write"
    assert workflow["permissions"]["id-token"] == "write"
    assert "master" in workflow[True]["push"]["branches"]
    assert "main" in workflow[True]["push"]["branches"]
    assert "v2" in workflow[True]["push"]["branches"]
    upload_pages = "actions/upload-pages-artifact@56afc609e74202658d3ffba0e8f6dda462b719fa"
    deploy_pages = "actions/deploy-pages@d6db90164ac5ed86f2b6aed7e0febac5b3c0c03e"
    build_steps = workflow["jobs"]["build"]["steps"]
    step_uses = [step.get("uses") for step in build_steps if "uses" in step]
    step_runs = [step.get("run") for step in build_steps if "run" in step]

    assert "astral-sh/setup-uv@d4b2f3b6ecc6e67c4457f6d3e41ec42d3d0fcb86" in step_uses
    assert "actions/configure-pages@983d7736d9b0ae728b81ab479565c72886d7745b" in step_uses
    assert upload_pages in step_uses
    assert "uv sync --frozen --group docs" in step_runs
    build = next(step for step in build_steps if step.get("name") == "Build site")
    assert "prepare-public-docs.py" in build["run"]
    assert 'cd "$RUNNER_TEMP/trade-learn-public-docs"' in build["run"]
    assert '"$DOCS_INTERPRETER" -m mkdocs build --strict' in build["run"]
    upload = next(
        step for step in build_steps if step.get("uses") == upload_pages
    )
    assert upload["with"]["path"] == "${{ runner.temp }}/trade-learn-public-docs/site"
    assert workflow["jobs"]["deploy"]["steps"][0]["uses"] == deploy_pages
