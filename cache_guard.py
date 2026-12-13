"""Keep Streamlit's caches in step with the code that is loaded.

When a source file changes (every push on Streamlit Cloud), Streamlit re-imports
every local module but keeps what ``st.cache_resource`` built from the old ones:
the track-record store and the forecasting models. What they return are
instances of the old classes, which ``st.cache_data`` cannot pickle, so the
forecast and the track record failed until someone rebooted the app.
"""
import sys


def outlived_its_module(obj: object) -> bool:
    """True when ``obj``'s class is no longer the one its module defines.

    That is the case once the module has been re-imported. Pickle saves a class
    by looking it up in its module by name, so this is the lookup pickle fails.
    """
    cls = type(obj)
    found = sys.modules.get(cls.__module__)
    for name in cls.__qualname__.split("."):
        found = getattr(found, name, None)
    return found is not cls
