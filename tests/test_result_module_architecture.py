from __future__ import annotations

import ast
import pickle
from pathlib import Path

import pytest

from omnitensor import plugins
from omnitensor.plugins import job_results, visual_index


def _tree(module) -> ast.Module:
    return ast.parse(Path(module.__file__).read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", ["JobResultError", "JobRecord", "JobResultStore"])
def test_job_result_barrel_imports_are_the_canonical_objects(name):
    canonical = getattr(job_results, name)
    assert getattr(plugins, name) is canonical
    assert canonical.__module__ == "omnitensor.plugins.job_results"


def test_visual_results_live_in_visual_indexing():
    assert visual_index.VisualLibraryResults.__module__ == "omnitensor.plugins.visual_index"


def test_new_job_records_pickle_with_the_canonical_module():
    record = job_results.JobRecord("job-1", None, None, 1.0)
    payload = pickle.dumps(record)
    assert b"omnitensor.plugins.job_results" in payload
    assert pickle.loads(payload) == record


def test_visual_result_fold_has_no_reverse_search_cycle():
    imports = {
        node.module
        for node in _tree(visual_index).body
        if isinstance(node, ast.ImportFrom) and node.level == 1
    }
    assert "search" in imports

    search_source = Path(visual_index.__file__).with_name("search.py").read_text(encoding="utf-8")
    search_imports = {
        node.module
        for node in ast.parse(search_source).body
        if isinstance(node, ast.ImportFrom) and node.level == 1
    }
    assert "visual_index" not in search_imports


def test_the_renamed_result_modules_are_gone():
    package = Path(job_results.__file__).parent
    assert not (package / "results.py").exists()
    assert not (package / "visual_results.py").exists()


def test_production_uses_the_canonical_job_result_module():
    source_root = Path(job_results.__file__).parents[1]
    offenders = []
    for path in source_root.rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        if "plugins.results" in source or "from .results" in source:
            offenders.append(path.relative_to(source_root))
    assert offenders == []
