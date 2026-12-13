"""Spotting objects whose module was re-imported, as Streamlit does after a code change."""
import importlib
import pickle
import sys

import pandas as pd
import pytest

import cache_guard

MODULE = "throwaway_module"


@pytest.fixture
def import_throwaway(tmp_path, monkeypatch):
    """Imports a module written for the test; deleting it from sys.modules forces a re-import."""
    (tmp_path / f"{MODULE}.py").write_text("class Thing:\n    class Part:\n        pass\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    yield lambda: importlib.import_module(MODULE)
    sys.modules.pop(MODULE, None)


def test_objects_of_the_loaded_classes_are_current(import_throwaway):
    module = import_throwaway()

    assert not cache_guard.outlived_its_module(module.Thing())
    assert not cache_guard.outlived_its_module(module.Thing.Part())


def test_builtin_and_library_objects_are_current():
    assert not cache_guard.outlived_its_module(42)
    assert not cache_guard.outlived_its_module(pd.DataFrame())


def test_an_object_built_before_a_reimport_is_stale_exactly_when_pickle_fails(import_throwaway):
    old = import_throwaway().Thing()
    del sys.modules[MODULE]
    new = import_throwaway().Thing()

    assert cache_guard.outlived_its_module(old)
    assert not cache_guard.outlived_its_module(new)
    with pytest.raises(pickle.PicklingError):
        pickle.dumps(old)
    pickle.dumps(new)
