"""PUT /labels in the live smoke test must pass a timeout (pack-agent-composer-5c3cfc06c3).

A requests call with no timeout waits forever if the container accepts the connection and then
stalls, which hangs the worker running the smoke test. This does not need a live container:
it drives test_update_labels_and_classify and fails if that PUT omits timeout.
"""
import importlib.util
from pathlib import Path
from unittest import mock

import pytest
import requests


def _load_classify():
    path = Path(__file__).resolve().parent / "test_classify.py"
    spec = importlib.util.spec_from_file_location("modernbert_smoke_classify_timeout", path)
    module = importlib.util.module_from_spec(spec)
    # The module probes MODERNBERT_BASE_URL at import. Keep this test offline.
    with mock.patch("requests.get", side_effect=requests.ConnectionError("no container")):
        spec.loader.exec_module(module)
    return module


def test_put_labels_passes_a_timeout_and_does_not_hang():
    module = _load_classify()
    seen = {}

    def fake_put(url, *args, **kwargs):
        seen["url"] = url
        seen["timeout"] = kwargs.get("timeout")
        if seen["timeout"] is None:
            pytest.fail(
                "requests.put to /labels has no timeout; a container that accepts "
                "and then stalls hangs this worker forever"
            )
        raise requests.Timeout("stalled")

    with mock.patch.object(module.requests, "put", fake_put):
        with pytest.raises(requests.Timeout):
            module.test_update_labels_and_classify()

    assert str(seen["url"]).endswith("/labels")
    timeout = seen["timeout"]
    if isinstance(timeout, tuple):
        assert timeout and all(isinstance(part, (int, float)) and part > 0 for part in timeout)
    else:
        assert isinstance(timeout, (int, float)) and timeout > 0
