#!/usr/bin/env python3

import boto3

import os

#from datetime import datetime

def upload_results_to_s3(filetype, file):
    """
    uploads to S3 named bucket/folder/filetype/file
    """

    s3_bucket = f"cw-genai-bm-results"
    folder_metadata = f"summary/metadata"
    folder_averages = f"summary/averaged"
    folder_insights = f"summary/insights"
    folder_runs = f"runs"
    folder_temp = f"temp"

    s3 = boto3.client('s3')
    abs_file = os.path.abspath(file)
    base_file = os.path.basename(file)
    print (f"{base_file, abs_file}")

    if (filetype == f"metadata"):
         s3.upload_file(str(abs_file), s3_bucket, f"{folder_metadata}/{base_file}")
         print(f"Uploaded to s3://{s3_bucket}/{folder_metadata}/{base_file}") 
    elif (filetype == f"averages"):
         s3.upload_file(str(abs_file), s3_bucket, f"{folder_averages}/{base_file}")
         print(f"Uploaded to s3://{s3_bucket}/{folder_averages}/{base_file}")    
    elif (filetype == f"runs"):
         s3.upload_file(str(abs_file), s3_bucket, f"{folder_runs}/{base_file}")
         print(f"Uploaded to s3://{s3_bucket}/{folder_runs}/{base_file}")
    elif (filetype == f"insights"):
         s3.upload_file(str(abs_file), s3_bucket, f"{folder_insights}/{base_file}")
         print(f"Uploaded to s3://{s3_bucket}/{folder_insights}/{base_file}")
    elif (filetype == f"temp"):
         s3.upload_file(str(abs_file), s3_bucket, f"{folder_temp}/{base_file}")
         print(f"Uploaded to s3://{s3_bucket}/{folder_temp}/{base_file}")
    else : 
         print ("Error: filetype needs to be one of metadata/averages/runs keyword")

    return

def main():

    upload_results_to_s3("insights", "vllm-xeon6-p-2026-03-05T2051/vllm-xeon6-p-2026-03-05T2051_insights.csv")
    upload_results_to_s3("metadata", "vllm-xeon6-p-2026-03-05T2051/vllm-xeon6-p-2026-03-05T2051_metadata.json")
    upload_results_to_s3("averages", "vllm-xeon6-p-2026-03-05T2051/vllm-xeon6-p-2026-03-05T2051_averaged.csv")
    upload_results_to_s3("runs", "vllm-xeon6-p-2026-03-05T2051/vllm-xeon6-p-2026-03-05T2051-1_rundata.csv")
#    upload_results_to_s3("temp", "vllm-xeon6-p-2026-03-05T2051/vllm-xeon6-p-2026-03-05T2051-1_concurrency_4.json")
#    upload_results_to_s3("temp", "vllm-xeon6-p-2026-03-05T2051/vllm-xeon6-p-2026-03-05T2051-1_concurrency_8.json")

if __name__ == "__main__":
    main()

