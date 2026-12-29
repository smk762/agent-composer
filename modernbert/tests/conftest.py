"""The host's Argus suite file must not reach the tests (as in rag-chat's conftest): argus_cortex reads the admin token
from it when the environment has none."""

import os

os.environ["ARGUS_ENV_FILE"] = "off"
