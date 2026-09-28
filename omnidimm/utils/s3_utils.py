# Copyright 2026 EPFL VILAB
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
import io
import os
import re

import boto3
import webdataset as wds
from boto3.s3.transfer import TransferConfig
from loguru import logger
from webdataset.handlers import reraise_exception


def upload_checkpoint(local_path: str, remote_path: str, is_folder=False) -> bool:
    """Upload a checkpoint file to remote storage.

    Args:
        local_path: Local file path
        remote_path: Remote path (s3://...)
        is_folder: Whether the local_path is a folder

    Returns:
        True if successful
    """
    if remote_path.startswith("s3://"):
        save_on_s3(local_path, remote_path)
        logger.info(f"Uploaded checkpoint to {remote_path}")
        return True
    raise ValueError(f"Unknown remote path scheme: {remote_path}. Only s3:// is supported.")


def download_checkpoint(remote_path: str, local_path: str, is_folder=False) -> bool:
    """Download a checkpoint file from remote storage.

    Args:
        remote_path: Remote path (s3://...)
        local_path: Local file path to save to

    Returns:
        True if successful
    """
    if remote_path.startswith("s3://"):
        download_from_s3(remote_path, local_path)
        logger.info(f"Downloaded checkpoint from {remote_path}")
        return True
    raise ValueError(f"Unknown remote path scheme: {remote_path}. Only s3:// is supported.")


def save_on_s3(filename, s3_path):

    s3_client = boto3.client(
        service_name="s3",
        aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
        endpoint_url=os.environ["AWS_S3_ENDPOINT"],
    )

    _, bucket, key, _ = re.split("s3://(.*?)/(.*)$", s3_path)

    s3_client.upload_file(filename, bucket, key)


def download_from_s3(s3_path, filename, multipart_threshold_mb=512, multipart_chunksize_mb=512):

    MB = 1024**2
    transfer_config = TransferConfig(
        multipart_threshold=multipart_threshold_mb * MB,
        multipart_chunksize=multipart_chunksize_mb * MB,
        max_io_queue=1000,
    )

    s3_client = boto3.client(
        service_name="s3",
        aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
        endpoint_url=os.environ["AWS_S3_ENDPOINT"],
    )

    _, bucket, key, _ = re.split("s3://(.*?)/(.*)$", s3_path)

    s3_client.download_file(bucket, key, filename, Config=transfer_config)


def override_wds_s3_tar_loading(
    s3_multipart_threshold_mb, s3_multipart_chunksize_mb, s3_max_io_queue
):

    # When loading from S3 using boto3, hijack webdatasets tar loading
    MB = 1024**2
    transfer_config = TransferConfig(
        multipart_threshold=s3_multipart_threshold_mb * MB,
        multipart_chunksize=s3_multipart_chunksize_mb * MB,
        max_io_queue=s3_max_io_queue,
    )

    s3_client = boto3.client(
        service_name="s3",
        aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
        endpoint_url=os.environ["AWS_S3_ENDPOINT"],
    )

    def get_bytes_io(path):
        byte_io = io.BytesIO()
        _, bucket, key, _ = re.split("s3://(.*?)/(.*)$", path)
        s3_client.download_fileobj(bucket, key, byte_io, Config=transfer_config)
        byte_io.seek(0)
        return byte_io

    def gopen_with_s3(url, mode="rb", bufsize=8192, **kw):
        """gopen from webdataset, but with s3 support"""
        if url.startswith("s3://"):
            return get_bytes_io(url)
        else:
            return wds.gopen.gopen(url, mode, bufsize, **kw)

    def url_opener(data, handler=reraise_exception, **kw):
        for sample in data:
            url = sample["url"]
            try:
                stream = gopen_with_s3(url, **kw)
                sample.update(stream=stream)
                yield sample
            except Exception as exn:
                exn.args = exn.args + (url,)
                if handler(exn):
                    continue
                else:
                    break

    wds.tariterators.url_opener = url_opener
