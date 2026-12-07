import os

DEV_AUTH_BYPASS = os.getenv("DEV_AUTH_BYPASS", "0") == "1"
ADMIN_OPEN = os.environ.get("ARGUS_ADMIN_OPEN", "")
ALLOW_PLAINTEXT = os.getenv("ALLOW_PLAINTEXT_PROVIDER_KEYS")
