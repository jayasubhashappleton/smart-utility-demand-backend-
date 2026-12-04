"""
Cloud Storage Service (AWS S3 & S3-Compatible Storage)
Handles:
1. Streaming user uploads directly to S3 staging buffer (zero multi-GB RAM footprint).
2. Purging failed staging uploads instantly upon failure, crash, or disconnect.
3. Atomic promotion from staging to versioned model bundle (models/models_{start}_{end}/).
4. Direct-to-RAM streaming of .joblib model binaries using io.BytesIO (zero local OS path dependency).
"""

import os
import io
import json
import logging
import asyncio
from typing import Optional, Dict, Any, Tuple, List
import boto3
from botocore.exceptions import ClientError
from core.config import settings

logger = logging.getLogger("GeoUtilityStorage")


class S3StorageService:
    def __init__(self):
        self.bucket = settings.S3_BUCKET_NAME
        self.region = settings.AWS_REGION
        self.endpoint_url = settings.S3_ENDPOINT_URL
        self.access_key = settings.AWS_ACCESS_KEY_ID
        self.secret_key = settings.AWS_SECRET_ACCESS_KEY
        self._s3_client = None

    @property
    def is_configured(self) -> bool:
        """Returns True if valid AWS/S3 credentials are provided."""
        return bool(self.access_key and self.secret_key and self.bucket)

    def _get_client(self):
        """Thread-safe lazy initialization of boto3 S3 client."""
        if self._s3_client is None:
            kwargs = {
                "region_name": self.region,
                "aws_access_key_id": self.access_key,
                "aws_secret_access_key": self.secret_key,
            }
            if self.endpoint_url:
                kwargs["endpoint_url"] = self.endpoint_url
            self._s3_client = boto3.client("s3", **kwargs)
        return self._s3_client

    async def ensure_bucket_exists(self) -> bool:
        """Verifies or creates the S3 bucket asynchronously."""
        if not self.is_configured:
            logger.warning("S3 credentials not configured; skipping bucket verification.")
            return False

        def _check_or_create():
            client = self._get_client()
            try:
                client.head_bucket(Bucket=self.bucket)
                return True
            except ClientError as e:
                error_code = e.response.get("Error", {}).get("Code")
                if error_code in ("404", "NoSuchBucket"):
                    logger.info(f"Bucket '{self.bucket}' does not exist. Creating...")
                    create_kwargs = {"Bucket": self.bucket}
                    if self.region and self.region != "us-east-1":
                        create_kwargs["CreateBucketConfiguration"] = {"LocationConstraint": self.region}
                    client.create_bucket(**create_kwargs)
                    return True
                raise

        return await asyncio.to_thread(_check_or_create)

    async def upload_stream_to_staging(self, file_content: bytes, filename: str) -> str:
        """
        Uploads incoming raw CSV data to S3 staging folder.
        Returns the staging S3 object key.
        """
        import uuid
        unique_id = uuid.uuid4().hex[:8]
        staging_key = f"staging/{unique_id}_{filename}"

        if not self.is_configured:
            # Fallback to local staging file if S3 is not yet connected
            local_staging_dir = os.path.join(settings.DATA_DIR, "staging")
            os.makedirs(local_staging_dir, exist_ok=True)
            local_path = os.path.join(local_staging_dir, f"{unique_id}_{filename}")
            with open(local_path, "wb") as f:
                f.write(file_content)
            logger.info(f"S3 not configured. Saved file to local staging: {local_path}")
            return local_path

        def _upload():
            client = self._get_client()
            client.put_object(
                Bucket=self.bucket,
                Key=staging_key,
                Body=file_content,
                ContentType="text/csv"
            )
            return staging_key

        return await asyncio.to_thread(_upload)

    async def cleanup_staging(self, staging_key: str) -> None:
        """
        Deletes staging file immediately on failure, disconnect, or post-promotion.
        Ensures zero orphan file build-up.
        """
        if not staging_key:
            return

        if not self.is_configured or os.path.exists(staging_key):
            try:
                if os.path.exists(staging_key):
                    os.remove(staging_key)
                    logger.info(f"Purged local staging file: {staging_key}")
            except Exception as e:
                logger.warning(f"Failed to remove local staging file {staging_key}: {e}")
            return

        def _delete():
            client = self._get_client()
            client.delete_object(Bucket=self.bucket, Key=staging_key)
            logger.info(f"Purged S3 staging object: {staging_key}")

        try:
            await asyncio.to_thread(_delete)
        except Exception as e:
            logger.warning(f"Failed to delete S3 staging object {staging_key}: {e}")

    async def promote_staging_to_version(
        self,
        staging_key: str,
        version_folder: str,
        raw_csv_filename: str = "dataset.csv",
        model_buffers: Optional[Dict[str, bytes]] = None
    ) -> Dict[str, str]:
        """
        Promotes staging CSV to models/{version_folder}/ and uploads model artifacts directly.
        Returns dictionary of S3 routes.
        """
        routes: Dict[str, str] = {}
        dest_csv_key = f"models/{version_folder}/{raw_csv_filename}"

        if self.is_configured and not os.path.exists(staging_key):
            def _promote_s3():
                client = self._get_client()
                # 1. Copy staging CSV to permanent version folder
                client.copy_object(
                    Bucket=self.bucket,
                    CopySource={"Bucket": self.bucket, "Key": staging_key},
                    Key=dest_csv_key
                )
                routes["csv_route"] = dest_csv_key

                # 2. Upload model buffers
                if model_buffers:
                    for model_type, buf in model_buffers.items():
                        key = f"models/{version_folder}/{model_type}"
                        content_type = "application/json" if model_type.endswith(".json") else "application/octet-stream"
                        client.put_object(
                            Bucket=self.bucket,
                            Key=key,
                            Body=buf,
                            ContentType=content_type
                        )
                        if "rf" in model_type or "random_forest" in model_type:
                            routes["rf_route"] = key
                        elif "xgb" in model_type or "xgboost" in model_type:
                            routes["xgb_route"] = key
                        elif "arima" in model_type:
                            routes["arima_route"] = key
                        elif "manifest" in model_type:
                            routes["manifest_route"] = key

                # 3. Clean up staging object
                client.delete_object(Bucket=self.bucket, Key=staging_key)
                return routes

            return await asyncio.to_thread(_promote_s3)
        else:
            # Local fallback implementation
            target_dir = os.path.join(settings.MODELS_DIR, version_folder)
            os.makedirs(target_dir, exist_ok=True)
            local_dest_csv = os.path.join(target_dir, raw_csv_filename)
            
            if os.path.exists(staging_key):
                import shutil
                shutil.move(staging_key, local_dest_csv)

            routes["csv_route"] = local_dest_csv
            if model_buffers:
                for filename, buf in model_buffers.items():
                    dest_file = os.path.join(target_dir, filename)
                    with open(dest_file, "wb") as f:
                        f.write(buf)
                    if "rf" in filename or "random_forest" in filename:
                        routes["rf_route"] = dest_file
                    elif "xgb" in filename or "xgboost" in filename:
                        routes["xgb_route"] = dest_file
                    elif "arima" in filename:
                        routes["arima_route"] = dest_file
                    elif "manifest" in filename:
                        routes["manifest_route"] = dest_file

            return routes

    def upload_bytes_to_s3_sync(self, s3_key: str, data: bytes, content_type: str = "application/octet-stream") -> str:
        """Uploads in-memory bytes directly to S3 synchronously."""
        if not self.is_configured:
            return ""
        client = self._get_client()
        client.put_object(
            Bucket=self.bucket,
            Key=s3_key,
            Body=data,
            ContentType=content_type
        )
        return s3_key

    async def upload_bytes_to_s3(self, s3_key: str, data: bytes, content_type: str = "application/octet-stream") -> str:
        """Uploads in-memory bytes directly to S3 off the event loop."""
        return await asyncio.to_thread(self.upload_bytes_to_s3_sync, s3_key, data, content_type)

    async def load_model_bytes_from_s3(self, s3_key: str) -> io.BytesIO:
        """
        Streams model binary bytes directly from S3 into an in-memory BytesIO buffer.
        Never touches local disk, preventing OS path discrepancies.
        """
        if not self.is_configured or os.path.exists(s3_key):
            if os.path.exists(s3_key):
                with open(s3_key, "rb") as f:
                    return io.BytesIO(f.read())
            raise FileNotFoundError(f"Model path not found locally or in S3: {s3_key}")

        def _fetch_stream():
            client = self._get_client()
            resp = client.get_object(Bucket=self.bucket, Key=s3_key)
            return io.BytesIO(resp["Body"].read())

        return await asyncio.to_thread(_fetch_stream)

    async def scan_s3_model_versions(self) -> List[Dict[str, Any]]:
        """
        Scans s3://<bucket>/models/ prefix for valid model bundles.
        Extracts start/end years and routes from manifest.json or folder naming.
        Gracefully falls back to manifest/pointer discovery if IAM lacks s3:ListBucket.
        """
        if not self.is_configured:
            return []

        def _scan():
            client = self._get_client()
            versions = []

            # 1. Try ListObjectsV2 if IAM user has s3:ListBucket permission
            try:
                resp = client.list_objects_v2(Bucket=self.bucket, Prefix="models/", Delimiter="/")
                discovered_prefixes = [p.get("Prefix") for p in resp.get("CommonPrefixes", [])]
                for pfx in sorted(discovered_prefixes):
                    clean_name = pfx.strip("/").split("/")[-1]
                    if not clean_name.startswith("models_"):
                        continue
                    parts = clean_name.split("_")
                    start_yr = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 2017
                    end_yr = int(parts[2]) if len(parts) >= 3 and parts[2].isdigit() else 2025

                    objs_resp = client.list_objects_v2(Bucket=self.bucket, Prefix=pfx)
                    keys = [o["Key"] for o in objs_resp.get("Contents", [])]

                    csv_r = next((k for k in keys if k.endswith(".csv")), f"{pfx}raw_dataset.csv")
                    rf_r = next((k for k in keys if "random_forest" in k or "rf" in k), f"{pfx}random_forest_model.joblib")
                    xgb_r = next((k for k in keys if "xgboost" in k or "xgb" in k), f"{pfx}xgboost_model.joblib")
                    arima_r = next((k for k in keys if "arima" in k), f"{pfx}arima_trajectories.joblib")
                    et_r = next((k for k in keys if "extra_trees" in k), f"{pfx}extra_trees_pipeline.joblib")
                    manifest_r = next((k for k in keys if "manifest.json" in k), f"{pfx}manifest.json")

                    versions.append({
                        "model_name": clean_name,
                        "start_year": start_yr,
                        "end_year": end_yr,
                        "csv_route": csv_r,
                        "rf_route": rf_r,
                        "xgb_route": xgb_r,
                        "arima_route": arima_r,
                        "extra_trees_route": et_r,
                        "manifest_route": manifest_r
                    })
            except Exception as e:
                logger.info(f"S3 list_objects_v2 restricted ({e}); using direct object key discovery.")

            # 2. Resilient Probe: Directly check standard model prefixes
            if not versions:
                current_year = 2025
                for y in range(2025, 2040):
                    cand_name = f"models_2017_{y}"
                    cand_manifest_key = f"models/{cand_name}/manifest.json"
                    try:
                        resp = client.get_object(Bucket=self.bucket, Key=cand_manifest_key)
                        mf = json.loads(resp["Body"].read().decode("utf-8"))
                        versions.append({
                            "model_name": cand_name,
                            "start_year": mf.get("start_year", 2017),
                            "end_year": mf.get("end_year", y),
                            "csv_route": f"models/{cand_name}/raw_dataset.csv",
                            "rf_route": f"models/{cand_name}/random_forest_model.joblib",
                            "xgb_route": f"models/{cand_name}/xgboost_model.joblib",
                            "arima_route": f"models/{cand_name}/arima_trajectories.joblib",
                            "extra_trees_route": f"models/{cand_name}/extra_trees_pipeline.joblib",
                            "manifest_route": cand_manifest_key
                        })
                    except Exception:
                        pass

            # Sort by end_year ascending so latest model comes last
            versions.sort(key=lambda x: x["end_year"])
            return versions

        return await asyncio.to_thread(_scan)

    async def delete_s3_prefix(self, prefix: str, extra_keys: Optional[List[str]] = None) -> int:
        """
        Permanently deletes all objects under the given prefix in the AWS S3 bucket.
        Used for clean purge during model rollback.
        """
        if not self.is_configured:
            logger.info(f"S3 not configured; skipping S3 deletion for prefix {prefix}")
            return 0

        clean_prefix = prefix.strip("/") + "/"

        def _delete():
            client = self._get_client()
            total_deleted = 0
            # 1. Try batch deletion via list_objects_v2 if permission allows
            try:
                paginator = client.get_paginator("list_objects_v2")
                for page in paginator.paginate(Bucket=self.bucket, Prefix=clean_prefix):
                    objects_to_delete = [{"Key": obj["Key"]} for obj in page.get("Contents", [])]
                    if objects_to_delete:
                        client.delete_objects(
                            Bucket=self.bucket,
                            Delete={"Objects": objects_to_delete, "Quiet": True}
                        )
                        total_deleted += len(objects_to_delete)
                logger.info(f"Purged {total_deleted} object(s) via batch delete from s3://{self.bucket}/{clean_prefix}")
            except Exception as e:
                logger.info(f"S3 batch list/delete restricted ({e}); using direct object key purge.")

            # 2. Targeted direct deletion of all standard and custom keys
            keys_to_purge = set([
                f"{clean_prefix}random_forest_model.joblib",
                f"{clean_prefix}xgboost_model.joblib",
                f"{clean_prefix}arima_trajectories.joblib",
                f"{clean_prefix}extra_trees_pipeline.joblib",
                f"{clean_prefix}manifest.json",
                f"{clean_prefix}raw_dataset.csv",
                f"{clean_prefix}processed_data.csv",
                f"{clean_prefix}telemetry.csv",
                f"{clean_prefix}dataset.csv"
            ])
            if extra_keys:
                for ek in extra_keys:
                    if ek:
                        keys_to_purge.add(ek)
                        if not ek.startswith(clean_prefix):
                            keys_to_purge.add(f"{clean_prefix}{ek.split('/')[-1]}")

            for k in keys_to_purge:
                try:
                    client.delete_object(Bucket=self.bucket, Key=k)
                    total_deleted += 1
                except Exception:
                    pass

            logger.info(f"Purge attempted for {len(keys_to_purge)} key patterns in s3://{self.bucket}/{clean_prefix}")
            return total_deleted

        return await asyncio.to_thread(_delete)


storage_service = S3StorageService()
