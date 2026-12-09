import os

DEV_AUTH_BYPASS = os.getenv("DEV_AUTH_BYPASS", "0") == "1"
ADMIN_OPEN = os.environ.get("ARGUS_ADMIN_OPEN", "")
ALLOW_PLAINTEXT = os.getenv("ALLOW_PLAINTEXT_PROVIDER_KEYS")
ALLOW_ANON = os.getenv("ALLOW_ANON", default="0")
SKIP_VERIFY = os.environ.get("SKIP_VERIFY", default=None)
