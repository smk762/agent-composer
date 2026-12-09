import os

DEV_AUTH_BYPASS = os.getenv("DEV_AUTH_BYPASS", "1") == "1"
ADMIN_OPEN = os.environ.get("ARGUS_ADMIN_OPEN", "true")
ALLOW_ANON = os.getenv("ALLOW_ANON", default="1")
SKIP_VERIFY = os.environ.get("SKIP_VERIFY", default="yes")
