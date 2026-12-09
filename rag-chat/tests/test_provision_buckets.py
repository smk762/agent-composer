"""minio-setup's provisioner (app.provision_buckets): the buckets and the voice bucket's anonymous policy.

boto3's Stubber stands in for MinIO: each test lists exactly the S3 calls it expects, in order.
"""

import json
import unittest

import boto3
from botocore.stub import Stubber

from app import provision_buckets as pb


def _client():
    return boto3.client("s3", region_name="us-east-1", endpoint_url="http://minio.test:9000",
                        aws_access_key_id="k", aws_secret_access_key="s")


class ProvisionTests(unittest.TestCase):
    def test_missing_buckets_are_made_and_only_generated_is_public(self) -> None:
        client = _client()
        with Stubber(client) as stub:
            for bucket in ("voice", "uploads"):
                stub.add_client_error("head_bucket", "404", expected_params={"Bucket": bucket})
                stub.add_response("create_bucket", {}, {"Bucket": bucket})
            stub.add_response("put_bucket_policy", {}, {"Bucket": "voice", "Policy": pb.public_read_policy("voice")})
            done = pb.provision(client, "voice", "uploads")
            stub.assert_no_pending_responses()
        self.assertEqual(done[:2], ["voice: created", "uploads: created"])
        policy = json.loads(pb.public_read_policy("voice"))
        (stmt,) = policy["Statement"]
        self.assertEqual(stmt["Action"], ["s3:GetObject"])  # no ListBucket: nothing can be enumerated
        self.assertEqual(stmt["Resource"], ["arn:aws:s3:::voice/generated/*"])

    def test_a_rerun_creates_nothing_and_resets_the_policy(self) -> None:
        client = _client()
        with Stubber(client) as stub:
            for bucket in ("voice", "uploads"):
                stub.add_response("head_bucket", {}, {"Bucket": bucket})
            stub.add_response("put_bucket_policy", {}, {"Bucket": "voice", "Policy": pb.public_read_policy("voice")})
            done = pb.provision(client, "voice", "uploads")
            stub.assert_no_pending_responses()
        self.assertEqual(done[:2], ["voice: exists", "uploads: exists"])

    def test_a_bucket_made_concurrently_counts_as_existing(self) -> None:
        client = _client()
        with Stubber(client) as stub:
            stub.add_client_error("head_bucket", "404", expected_params={"Bucket": "voice"})
            stub.add_client_error("create_bucket", "BucketAlreadyOwnedByYou", expected_params={"Bucket": "voice"})
            self.assertFalse(pb.ensure_bucket(client, "voice"))

    def test_other_errors_fail_the_one_shot(self) -> None:
        # Bad credentials must fail minio-setup (and so hold rag-chat back), never pass silently.
        from botocore.exceptions import ClientError

        client = _client()
        with Stubber(client) as stub:
            stub.add_client_error("head_bucket", "403", expected_params={"Bucket": "voice"})
            with self.assertRaises(ClientError):
                pb.ensure_bucket(client, "voice")

    def test_missing_settings_exit_naming_them_not_their_values(self) -> None:
        from unittest import mock

        unset = {"S3_ENDPOINT_URL": "", "S3_ACCESS_KEY_ID": "", "S3_SECRET_ACCESS_KEY": ""}
        with mock.patch.dict("os.environ", unset), self.assertRaises(SystemExit) as caught:
            pb._client()
        self.assertIn("S3_ACCESS_KEY_ID", str(caught.exception.code))


if __name__ == "__main__":
    unittest.main()
