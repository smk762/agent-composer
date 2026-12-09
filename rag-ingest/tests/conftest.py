"""Test setup that has to run before ``app`` is imported (#95).

``app`` reads settings through ``argus_cortex.settings`` at import, which also reads the host's
Argus suite file (``/etc/argus/suite.env``, or whatever ``ARGUS_ENV_FILE`` names). A value in a
developer's suite file must not change a test's result, nor show up in a failed assert. CI runs
these tests with unittest, which skips this file, so the workflow sets the same variable.
"""

import os

os.environ["ARGUS_ENV_FILE"] = "off"
