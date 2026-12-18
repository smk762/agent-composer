"""Test setup that has to run before ``app`` is imported (#95).

``app`` reads settings through ``argus_cortex.settings`` at import, which also reads the host's
Argus suite file (``/etc/argus/suite.env``, or whatever ``ARGUS_ENV_FILE`` names). A value in a
developer's suite file must not change a test's result, nor show up in a failed assert. CI runs
these tests with unittest, which skips this file, so the workflow sets the same variable.
"""

import os

os.environ["ARGUS_ENV_FILE"] = "off"

# Property tests (hypothesis): CI runs a fixed set of examples, so a red run is the same run on a re-try and a
# green one doesn't hide a flake behind luck; a local run explores new ones. HYPOTHESIS_PROFILE=deep hunts
# (thousands of examples per test) when one of the functions under a property test changes. unittest (CI)
# skips this file, so each property test module starts with ``import conftest``.
from hypothesis import settings as _hyp  # noqa: E402

_hyp.register_profile("ci", derandomize=True, deadline=None, print_blob=True, database=None)
_hyp.register_profile("dev", deadline=None)
_hyp.register_profile("deep", deadline=None, max_examples=3000)
_hyp.load_profile(os.environ.get("HYPOTHESIS_PROFILE") or ("ci" if os.environ.get("CI") else "dev"))
