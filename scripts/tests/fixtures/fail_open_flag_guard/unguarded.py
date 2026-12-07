import os

DEV_AUTH_BYPASS = os.getenv("DEV_AUTH_BYPASS", "1") == "1"
ADMIN_OPEN = os.environ.get("ARGUS_ADMIN_OPEN", "true")
