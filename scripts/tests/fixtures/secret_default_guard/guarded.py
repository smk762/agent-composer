import os

API_TOKEN = os.getenv("API_TOKEN", "")
DB_PASSWORD = os.environ.get("DB_PASSWORD")
KEY_PREFIX = os.getenv("NONCE_KEY_PREFIX", "ingest:nonce:")
TOKEN_TTL_S = os.getenv("TOKEN_TTL_S", "300")  # a setting about a token, not a secret
