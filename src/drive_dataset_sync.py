"""Copy only verified timber photos from a private Google Drive folder to a CPU host.

Designed for a service account shared as Viewer on the image folder.
Credentials are read from an environment variable (never written to disk).
Data are copied to the CPU host, NOT to the user's phone or public GitHub.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
from collections import defaultdict
from pathlib import Path

DEFAULT_FOLDER_ID = "1TDhOO_jL9aqVTkabpjXqLxKuO9IZa_8R"
FOLDER_MIME = "application/vnd.google-apps.folder"
CREDENTIAL_ENV = "TIMBER_DRIVE_SERVICE_ACCOUNT_JSON"
FOLDER_ALIASES = {"arere": "arere1", "teak": "teak1"}


def safe_component(component: str) -> str:
    """Reject path traversal and accidental exposure of arbitrary local files."""
    if (not component or component in {".", ".."} or component.startswith(".")
            or "/" in component or "\\" in component or "\x00" in component):
        raise ValueError("Unsafe folder or filename in manifest.")
    return component


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dataset_plan(manifest: Path) -> dict[str, list[dict]]:
    with manifest.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("Empty image manifest.")
    mapping: dict[str, list[dict]] = defaultdict(list)
    paths = set()
    for row in rows:
        orig_folder = safe_component(row["folder"])
        filename = safe_component(row["orig_name"])
        source_folder = FOLDER_ALIASES.get(orig_folder, orig_folder)
        relative_path = f"{source_folder}/{filename}"
        if relative_path in paths:
            raise ValueError(f"Duplicate source photo: {relative_path}")
        paths.add(relative_path)
        digest = row["sha256"].lower()
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError(f"Invalid hash: {relative_path}")
        mapping[source_folder].append({"name": filename, "sha256": digest})
    return dict(sorted(mapping.items()))


def load_client():
    """Authenticate from a Kaggle Secret or equivalent private environment."""
    raw = os.environ.get(CREDENTIAL_ENV)
    if not raw:
        raise RuntimeError(
            f"Missing {CREDENTIAL_ENV}. Configure the service-account JSON "
            "in Kaggle Secrets and grant that email Viewer access to the "
            "Google Drive image folder. Never paste the JSON into notebooks.")
    try:
        data = json.loads(raw)
        if data.get("type") != "service_account":
            raise ValueError("Credentials must be a Google service account.")
        from google.oauth2 import service_account
        from googleapiclient.discovery import build
        credentials = service_account.Credentials.from_service_account_info(
            data, scopes=["https://www.googleapis.com/auth/drive.readonly"])
        return build("drive", "v3", credentials=credentials, cache_discovery=False)
    except (ValueError, KeyError) as exc:
        raise RuntimeError("Invalid service-account credentials.") from exc


def list_children(client, folder_id: str) -> dict[str, dict]:
    all_items = {}
    token = None
    while True:
        page = client.files().list(
            q=f"'{folder_id}' in parents and trashed = false",
            pageSize=1000,
            pageToken=token,
            fields="nextPageToken,files(id,name,mimeType,size)",
            supportsAllDrives=True,
            includeItemsFromAllDrives=True,
        ).execute(num_retries=3)
        for item in page.get("files", []):
            name = item["name"]
            if name in all_items:
                raise ValueError(f"Duplicate cloud filenames in one folder: {name}")
            all_items[name] = item
        token = page.get("nextPageToken")
        if not token:
            break
    return all_items


def copy_photos(client, folder_id: str, manifest: Path, destination: Path,
                max_images: int = 0) -> dict:
    """Copy source photos, verify hashes, and skip already verified local copies."""
    from googleapiclient.http import MediaIoBaseDownload

    plan = dataset_plan(manifest)
    root_folders = list_children(client, folder_id)
    expected = sum(len(items) for items in plan.values())
    if max_images < 0:
        raise ValueError("max_images cannot be negative.")
    total = 0
    copied = 0
    reused = 0
    for folder, photos in plan.items():
        if max_images and total >= max_images:
            break
        cloud_folder = root_folders.get(folder)
        if not cloud_folder or cloud_folder["mimeType"] != FOLDER_MIME:
            raise FileNotFoundError(f"Google Drive specimen folder missing: {folder}")
        cloud_files = list_children(client, cloud_folder["id"])
        local_folder = destination / folder
        local_folder.mkdir(parents=True, exist_ok=True)
        for photo in photos:
            if max_images and total >= max_images:
                break
            name, digest = photo["name"], photo["sha256"]
            entry = cloud_files.get(name)
            if entry is None or entry.get("mimeType") == FOLDER_MIME:
                raise FileNotFoundError(f"Google Drive photograph missing: {folder}/{name}")
            local = local_folder / name
            if local.exists():
                if sha256(local) != digest:
                    raise ValueError(f"Existing local photo has wrong hash: {folder}/{name}")
                reused += 1
            else:
                partial = local.with_name(local.name + ".download")
                if partial.exists():
                    partial.unlink()  # temporary incomplete copy only
                try:
                    request = client.files().get_media(fileId=entry["id"], supportsAllDrives=True)
                    with partial.open("wb") as output:
                        transfer = MediaIoBaseDownload(output, request, chunksize=1024 * 1024)
                        done = False
                        while not done:
                            _, done = transfer.next_chunk(num_retries=3)
                    if sha256(partial) != digest:
                        raise ValueError(f"Downloaded photo hash mismatch: {folder}/{name}")
                    os.replace(partial, local)
                finally:
                    if partial.exists():
                        partial.unlink()
                copied += 1
            total += 1
            if total % 25 == 0 or total == expected or (max_images and total == max_images):
                print(f"Verified {total}/{expected} source photos (new {copied}, reused {reused})",
                      flush=True)
    return {
        "manifest_images": expected, "verified_in_this_run": total,
        "newly_copied": copied, "reused_from_cache": reused,
        "complete": total == expected,
        "destination": str(destination),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--drive-folder-id", default=DEFAULT_FOLDER_ID)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-images", type=int, default=0,
                        help="For small connectivity checks; 0 copies all manifest photos.")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if not args.output_dir.is_absolute():
        raise ValueError("Specify an absolute output directory.")
    result = copy_photos(load_client(), args.drive_folder_id,
                         args.manifest, args.output_dir, args.max_images)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
