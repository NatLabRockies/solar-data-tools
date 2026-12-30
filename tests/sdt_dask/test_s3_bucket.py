import pytest

pytest.importorskip("boto3")

import boto3
from botocore.exceptions import ClientError
from botocore.stub import Stubber
from sdt_dask.dataplugs.S3Bucket_plug import S3Bucket


@pytest.fixture
def bucket(monkeypatch):
    client = boto3.client(
        "s3",
        region_name="us-east-1",
        aws_access_key_id="testing",
        aws_secret_access_key="testing",
        endpoint_url="http://localhost",
    )
    plug = S3Bucket("example-bucket")
    monkeypatch.setattr(plug, "_create_s3_client", lambda: client)
    with Stubber(client) as stub:
        yield plug, stub
        stub.assert_no_pending_responses()


def test_pull_keys_follows_continuation_tokens(bucket):
    plug, stub = bucket
    keys = [f"site/{i:04d}.csv" for i in range(1001)]
    stub.add_response(
        "list_objects_v2",
        {
            "Contents": [{"Key": key} for key in keys[:1000]],
            "IsTruncated": True,
            "NextContinuationToken": "next",
        },
        {"Bucket": plug.bucket_name},
    )
    stub.add_response(
        "list_objects_v2",
        {"Contents": [{"Key": keys[-1]}], "IsTruncated": False},
        {"Bucket": plug.bucket_name, "ContinuationToken": "next"},
    )
    assert plug._pull_keys() == keys


def test_pull_keys_empty_bucket(bucket):
    plug, stub = bucket
    stub.add_response(
        "list_objects_v2", {"IsTruncated": False}, {"Bucket": plug.bucket_name}
    )
    assert plug._pull_keys() == []


def test_pull_keys_propagates_later_page_failure(bucket):
    plug, stub = bucket
    stub.add_response(
        "list_objects_v2",
        {
            "Contents": [{"Key": "first.csv"}],
            "IsTruncated": True,
            "NextContinuationToken": "next",
        },
        {"Bucket": plug.bucket_name},
    )
    stub.add_client_error(
        "list_objects_v2",
        service_error_code="AccessDenied",
        expected_params={"Bucket": plug.bucket_name, "ContinuationToken": "next"},
    )
    with pytest.raises(ClientError, match="AccessDenied"):
        plug._pull_keys()
