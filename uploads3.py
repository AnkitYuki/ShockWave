#!/usr/bin/env python3
import boto3
import glob
import os
import re
import sys

BUCKET = "cw-genai-bm-results"


def upload(file, folder):
    """uploads to s3://BUCKET/folder/file"""
    abs_file = os.path.abspath(file)
    try:
        boto3.client("s3").upload_file(abs_file, BUCKET, f"{folder}/{os.path.basename(file)}")
        print(f"Uploaded to s3://{BUCKET}/{folder}/{os.path.basename(file)}")
    except Exception as e:
        print(f"FAILED {file}: {e}")


def main():
    if len(sys.argv) < 2:
        print("Usage: sudo python3 uploads3.py <run_id>")
        sys.exit(1)

    run_id = sys.argv[1].strip()
    # strip the trailing run number: cw-p-2026-07-28T2016-1 -> cw-p-2026-07-28T2016
    m = re.match(r"^(.*T\d{4,6})-\d{1,3}$", run_id)
    prefix = m.group(1) if m else run_id

    # artifacts live in cwd, or in results-steady/<prefix>/ after cleanup moved them
    for d in [".", f"results-steady/{prefix}", f"../results-steady/{prefix}"]:
        if glob.glob(f"{d}/{prefix}*"):
            os.chdir(d)
            break
    else:
        print(f"No files found for {prefix}")
        sys.exit(1)

    print(f"Uploading {prefix} from {os.getcwd()}")

    for f in glob.glob(f"{prefix}_metadata.json"):
        upload(f, "summary/metadata")
    for f in glob.glob(f"{prefix}_averaged.csv"):
        upload(f, "summary/averaged")
    for f in glob.glob(f"{prefix}_insights.csv"):
        upload(f, "summary/insights")
    for f in sorted(glob.glob(f"{prefix}-*_rundata.csv")):
        upload(f, "runs")


if __name__ == "__main__":
    main()
