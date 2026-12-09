"""One-shot MinIO provisioning for compose's ``minio-setup`` service: ``python -m app.provision_buckets``.

Creates rag-chat's voice bucket (re-hosted and stitched audio) and media bucket when missing, and sets the voice
bucket's anonymous policy to GetObject on ``generated/*`` only (no ListBucket: a known URL plays, nothing can be
enumerated). Setting the policy replaces the bucket's whole policy, so a re-run drops an older, wider one. Safe to
run on every ``up``. argus-echo provisions its engines' own buckets.

It replaces an ``mc`` script: MinIO no longer publishes the ``minio/mc`` image anonymously (Docker Hub and quay
both answer 401), and rag-chat's image already carries boto3.

Env: ``S3_ENDPOINT_URL``, ``S3_ACCESS_KEY_ID``, ``S3_SECRET_ACCESS_KEY`` (required), ``TTS_BUCKET`` (default
``voice``), ``MEDIA_BUCKET`` (default ``uploads``), ``S3_REGION`` (default ``us-east-1``).
"""

from __future__ import annotations

import json
import os
import sys

PUBLIC_PREFIX = "generated/"


def public_read_policy(bucket: str) -> str:
    """Anonymous GetObject on ``<bucket>/generated/*`` and nothing else."""
    return json.dumps({
        "Version": "2012-10-17",
        "Statement": [{
            "Effect": "Allow",
            "Principal": {"AWS": ["*"]},
            "Action": ["s3:GetObject"],
            "Resource": [f"arn:aws:s3:::{bucket}/{PUBLIC_PREFIX}*"],
        }],
    })


def ensure_bucket(client, bucket: str) -> bool:
    """Create *bucket* unless it exists; True when it was created."""
    from botocore.exceptions import ClientError

    try:
        client.head_bucket(Bucket=bucket)
        return False
    except ClientError as exc:
        code = str(exc.response.get("Error", {}).get("Code", ""))
        if code not in {"404", "NoSuchBucket", "NotFound"}:
            raise
    try:
        client.create_bucket(Bucket=bucket)
    except ClientError as exc:
        # Another provisioner made it in between: that is the state we wanted.
        if exc.response.get("Error", {}).get("Code") not in {"BucketAlreadyOwnedByYou", "BucketAlreadyExists"}:
            raise
        return False
    return True


def provision(client, tts_bucket: str, media_bucket: str) -> list[str]:
    """Make both buckets and set the voice bucket's policy; returns what it did, one line each."""
    done = []
    for bucket in (tts_bucket, media_bucket):
        done.append(f"{bucket}: {'created' if ensure_bucket(client, bucket) else 'exists'}")
    client.put_bucket_policy(Bucket=tts_bucket, Policy=public_read_policy(tts_bucket))
    done.append(f"{tts_bucket}: anonymous GetObject on {PUBLIC_PREFIX}* only")
    return done


def _client():
    import boto3
    from botocore.config import Config

    missing = [k for k in ("S3_ENDPOINT_URL", "S3_ACCESS_KEY_ID", "S3_SECRET_ACCESS_KEY") if not os.getenv(k, "").strip()]
    if missing:
        sys.exit(f"minio-setup: set {', '.join(missing)} in .env (see .env.example)")
    return boto3.client(
        "s3",
        endpoint_url=os.environ["S3_ENDPOINT_URL"].strip(),
        aws_access_key_id=os.environ["S3_ACCESS_KEY_ID"].strip(),
        aws_secret_access_key=os.environ["S3_SECRET_ACCESS_KEY"].strip(),
        region_name=os.getenv("S3_REGION", "").strip() or "us-east-1",
        config=Config(signature_version="s3v4", s3={"addressing_style": "path"},
                      connect_timeout=10, read_timeout=30, retries={"max_attempts": 3}),
    )


def main() -> None:
    tts = os.getenv("TTS_BUCKET", "").strip() or "voice"
    media = os.getenv("MEDIA_BUCKET", "").strip() or "uploads"
    for line in provision(_client(), tts, media):
        print(f"minio-setup: {line}", flush=True)  # noqa: T201 one-shot CLI: its stdout is the compose log
    # The endpoint, never the credentials.
    endpoint = os.environ["S3_ENDPOINT_URL"].strip()
    print(f"minio ready @ {endpoint}: {tts} (public: {PUBLIC_PREFIX}), {media} (private)", flush=True)  # noqa: T201 one-shot CLI


if __name__ == "__main__":
    main()
