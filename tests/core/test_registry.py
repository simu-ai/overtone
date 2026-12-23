import sys
import textwrap

import pytest

import overtone.models as models
from overtone.core import Stage, registry


@pytest.fixture
def extra_models(monkeypatch, tmp_path):
    """Add tmp_path to the models search path; restore discovery state afterwards."""
    monkeypatch.setattr(models, "__path__", [*models.__path__, str(tmp_path)])
    before = set(sys.modules)
    yield tmp_path
    for m in set(sys.modules) - before:
        sys.modules.pop(m, None)
    monkeypatch.undo()
    registry.discover(refresh=True)


def test_discovers_real_models():
    assert {"mains", "calibration", "signal", "response"} <= set(registry.available())


def test_broken_model_reported(extra_models):
    pkg = extra_models / "broken"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("raise ImportError('boom')\n")
    (extra_models / "empty").mkdir()
    (extra_models / "empty" / "__init__.py").write_text("")
    registry.discover(refresh=True)
    errs = registry.errors()
    assert "boom" in errs["broken"]
    assert "empty" in errs
    assert "_template" not in errs and "template" not in registry.available()


def test_discovery_survives_broken_model(extra_models):
    good = extra_models / "good"
    good.mkdir()
    (good / "__init__.py").write_text(textwrap.dedent("""
        from overtone.models._template.model import TemplateComponent
        class Good(TemplateComponent):
            name = "good"
        COMPONENT = Good
    """))
    (extra_models / "broken").mkdir()
    (extra_models / "broken" / "__init__.py").write_text("raise ImportError('boom')\n")
    found = registry.discover(refresh=True)
    assert "good" in found and "broken" in registry.errors()
    assert registry.get("good") is found["good"]
    with pytest.raises(KeyError, match="good"):
        registry.get("nope")


def test_stage_parsed(extra_models):
    pkg = extra_models / "staged"
    pkg.mkdir()
    (pkg / "__init__.py").write_text(textwrap.dedent("""
        from overtone.models._template.model import TemplateComponent
        class Staged(TemplateComponent):
            name = "staged"
        COMPONENT = Staged
    """))
    (pkg / "MODEL.md").write_text("---\nname: staged\nstage: fit\nkind: noise\n---\n# Staged\n")
    registry.discover(refresh=True)
    assert registry.stage("staged") is Stage.FIT


def test_duplicate_name_reported_first_kept(extra_models):
    from overtone.models.mains.model import MainsComponent
    pkg = extra_models / "copycat"
    pkg.mkdir()
    (pkg / "__init__.py").write_text(textwrap.dedent("""
        from overtone.models._template.model import TemplateComponent
        class Copycat(TemplateComponent):
            name = "mains"
        COMPONENT = Copycat
    """))
    registry.discover(refresh=True)
    assert registry.get("mains") is MainsComponent
    err = registry.errors()["copycat"]
    assert "'mains'" in err and "'copycat'" in err
