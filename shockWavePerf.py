#!/usr/bin/env python3
import asyncio
import time
import numpy as np
import pandas as pd
from openai import AsyncOpenAI
from typing import List, Dict
import threading
import warnings
import json
import boto3
import random
import requests 
import re 
import os
import glob
from typing import List
from datetime import datetime
import argparse
import shutil
from pathlib import Path
from typing import List
import itertools


try:
    import pynvml
except ImportError:
    print("Warning: 'nvidia-ml-py' not found. GPU metrics will be disabled.")
    pynvml = None

from shockWaveHelpers import (
    load_config,
    load_instruction_dataset,
    load_translation_dataset,
    GPUMonitor,
    upload_to_s3,
    move_batch_artifacts,
    generate_insights_from_aggregate,
    processOutputs,
    get_vllm_engine_internals,
    getMetaData,
    aggregate_multiple_runs_per_concurrency
)

# ==========================================================
# CLI
# ==========================================================
parser = argparse.ArgumentParser(description="ShockWave Benchmark")
parser.add_argument("--runs", type=int, default=1)
parser.add_argument("--prefix", type=str)
parser.add_argument("--max_concurrency", type=int, default=1024)
parser.add_argument("--taskType", type=str, default="LanguageTranslation")
parser.add_argument("--mock_run", type=str, default="no")
parser.add_argument("--config", type=str, default="shockwave.conf")
args = parser.parse_args()

mock_run = args.mock_run.lower() == "yes"
config = load_config(args.config)
RESULT_DIR = config["RESULT_DIR"]
os.makedirs(RESULT_DIR, exist_ok=True)
MODEL_NAME = config["MODEL_NAME"]
BASE_URL = config["BASE_URL"]
API_KEY = config["API_KEY"]
TEMPERATURE = float(config["TEMPERATURE"])
PHASE_DURATION_SEC = int(config["PHASE_DURATION_SEC"])
RAMP_UP_SEC = int(config["RAMP_UP_SEC"])
COOLDOWN_SEC = int(config["COOLDOWN_SEC"])
GRACE_PERIOD_SEC = int(config["GRACE_PERIOD_SEC"])
MAX_TOKENS = int(config["MAX_TOKENS"])
BUCKET_NAME = config["BUCKET_NAME"]
PREFIX = args.prefix if args.prefix else config["PREFIX"]
TRANSLATION_DATA_SET = config["TRANSLATION_DATA_SET"]
ALPACA_DATA_SET = config["ALPACA_DATA_SET"]
total_requests_out = 0

# ------------------------------------------------------------------------
# REQUEST ENGINE
# ------------------------------------------------------------------------

async def make_request(client: AsyncOpenAI, prompt: str, request_id: int) -> Dict:
    # 1. Dynamically format the messages payload based on dataset type
    if isinstance(prompt, str):
        # Alpaca dataset: Wrap the flat string in a standard user role
        api_messages = [{"role": "user", "content": prompt}]
        fallback_len_str = prompt
    elif isinstance(prompt, list):
        # FLORES Translation dataset: It is ALREADY a formatted messages array
        api_messages = prompt
        fallback_len_str = json.dumps(prompt)
    else:
        api_messages = [{"role": "user", "content": str(prompt)}]
        fallback_len_str = str(prompt)

    metrics = {
        "request_id": request_id, "prompt": prompt, "response": "", "ttft": 0.0,
        "e2e": 0.0, "tpot": 0.0, "in_tokens": 0, "out_tokens": 0, "itl": [], "success": False, "error": ""
    }

    start_time = time.perf_counter()
    first_token_time = None
    last_token_time = None

    try:
        stream = await client.chat.completions.create(
            model=MODEL_NAME,
            messages=api_messages, 
            max_tokens=MAX_TOKENS,
            stream=True,
            stream_options={"include_usage": True},
            temperature=0.7
        )
        async for chunk in stream:
            now = time.perf_counter()
            if chunk.choices and len(chunk.choices) > 0:
                delta = chunk.choices[0].delta
                if delta and delta.content:
                    metrics["response"] += delta.content
                    if first_token_time is None:
                        first_token_time = now
                        metrics["ttft"] = (first_token_time - start_time) * 1000
                    if last_token_time is not None:
                        metrics["itl"].append((now - last_token_time) * 1000)
                    last_token_time = now

            if chunk.usage:
                metrics["in_tokens"] = chunk.usage.prompt_tokens
                metrics["out_tokens"] = chunk.usage.completion_tokens

        end_time = time.perf_counter()
        if metrics["in_tokens"] == 0: metrics["in_tokens"] = len(prompt) / 4
        if metrics["out_tokens"] == 0: metrics["out_tokens"] = len(metrics["response"]) / 4

        if first_token_time and metrics["out_tokens"] > 1:
            metrics["tpot"] = ((end_time - first_token_time) / (metrics["out_tokens"] - 1)) * 1000

        metrics["e2e"] = (end_time - start_time) * 1000
        metrics["success"] = True
    except Exception as e:
        metrics["error"] = str(e)
        metrics["success"] = False
    return metrics

# [FIXED] Prompt is now passed as a list so the worker picks a new one per request
async def steady_worker(client, stop_event, prompts, results, request_counter):
    global total_requests_out
    while not stop_event.is_set():
        req_id = next(request_counter)
        prompt = random.choice(prompts)
        result = await make_request(client, prompt, req_id)
        results.append(result)
        total_requests_out = total_requests_out + 1

# ------------------------------------------------------------------------
# MAIN BENCHMARK LOOP 
# ------------------------------------------------------------------------
async def run_sweep(promptList, batch_prefix, runId, currentConcurrencyLevel):
    # [FIXED] Added a timeout to the client so stuck connections drop eventually
    client = AsyncOpenAI(base_url=BASE_URL, api_key=API_KEY, timeout=60.0)

    # Start GPU Monitor
    #monitor = GPUMonitor()

    print(f"\n{'='*100}\n{'STEADY-STATE BENCHMARK':^100}\n{'='*100}")
    request_counter = itertools.count()

    for c in currentConcurrencyLevel:
        print(f"\n================ STARTING CONCURRENCY: {c} =====================")
        #monitor.start()
        results = []
        stop_event = asyncio.Event()

        # [FIXED] Pass the whole list of prompts, not a single choice
        workers = [
            asyncio.create_task(
                steady_worker(client, stop_event, promptList, results, request_counter)
            )
            for _ in range(c)
        ]

        duration_start = time.perf_counter()
        await asyncio.sleep(RAMP_UP_SEC)
        phase_start = time.perf_counter()

        # [FIXED] Capture engine state while requests are actually running
        engine_snapshot = await get_vllm_engine_internals()
        print(f"\n******************** ENGINE Snapshot", engine_snapshot)
        await asyncio.sleep(PHASE_DURATION_SEC)
        
        while total_requests_out < c:
            await asyncio.sleep(5)    # await until atleast concurrency count of requests has been met before issuing a stop

        # [FIXED] Signal workers to stop, but DO NOT hang infinitely waiting for them.
        stop_event.set()

        phase_end = time.perf_counter() #Bhasker - (Recommend), and then capture finish after all completions
        duration_end = time.perf_counter()

        done, pending = await asyncio.wait(workers,return_when=asyncio.ALL_COMPLETED) # timeout=10.0) # 10 seconds grace period

        # Force cancel any worker that is still hung on the network
        for task in pending:
            task.cancel()
            
        # Clear them from the event loop cleanly
        await asyncio.gather(*pending, return_exceptions=True)

        total_phase = phase_end - phase_start
        total_duration = duration_end - duration_start

        #monitor.stop()

        json_filename = f"{RESULT_DIR}/{runId}_concurrency_{c}.json"
        with open(json_filename, "w") as f:
            json.dump(results, f, indent=2)

        df = pd.DataFrame(results)
        if df.empty:
            print(f"All requests failed or timed out for concurrency {c}.")
            await asyncio.sleep(COOLDOWN_SEC)
            continue

        successful = df[df["success"] == True]
        failed = df[df["success"] == False]
        num_success = len(successful)
        num_failed = len(failed)

        if num_success == 0:
            print("All requests failed.")
            await asyncio.sleep(COOLDOWN_SEC)
            continue

        total_in_tokens = successful["in_tokens"].sum()
        total_out_tokens = successful["out_tokens"].sum()
        rps = num_success / total_duration
        out_tok_sec = total_out_tokens / total_duration
        in_tok_sec = total_in_tokens / total_duration

        def get_stats(series):
            if series.empty or series.isna().all():
                return {"avg": 0, "p50": 0, "p90": 0, "p95": 0, "p99": 0}
            return {
                "avg": series.mean(), "p50": series.quantile(0.50), "p90": series.quantile(0.90),
                "p95": series.quantile(0.95), "p99": series.quantile(0.99)
             }

        ttft_stats = get_stats(successful["ttft"])
        e2e_stats = get_stats(successful["e2e"])
        tpot_stats = get_stats(successful["tpot"])

        all_itls = [x for sublist in successful["itl"] if isinstance(sublist, list) for x in sublist]
        if all_itls:
            itl_avg = np.mean(all_itls)
            itl_p50 = np.percentile(all_itls, 50)
            itl_p95 = np.percentile(all_itls, 95)
            itl_p90 = np.percentile(all_itls, 90)
            itl_p99 = np.percentile(all_itls, 99)
        else:
            itl_avg = itl_p50 = itl_p90 = itl_p95 = itl_p99 = 0

        #gpu_stats = monitor.get_stats()
        
        # [FIXED] Pass batch globals safely (using global references initialized in main)
        processOutputs(batch_prefix, runId, num_success, total_requests_out, num_failed, c, total_duration, total_in_tokens, total_out_tokens,
             rps, out_tok_sec, ttft_stats, tpot_stats, itl_avg, itl_p50, itl_p90, itl_p95, itl_p99, 
             e2e_stats, mock_run, config, PHASE_DURATION_SEC)

        await asyncio.sleep(COOLDOWN_SEC)


if __name__ == "__main__":
    total_runs = args.runs
    taskType = args.taskType

    batch_time = datetime.now().strftime("%Y-%m-%dT%H%M")
    batch_prefix = f"{args.prefix}-{batch_time}"

#    concurrency_levels = []
#    current_c = 4
#    while current_c <= args.max_concurrency:
#        concurrency_levels.append(current_c)
#        current_c *= 2 
    concurrency_levels = [32, 64, 128, 256, 512, 768, 1024, 1536, 2048]
#    concurrency_levels = [768, 1024]

    if taskType == "LanguageTranslation":
        promptList = load_translation_dataset(TRANSLATION_DATA_SET)
    else:
        promptList = load_instruction_dataset(ALPACA_DATA_SET)

    for run_num in range(1, total_runs + 1):
        runId = f"{batch_prefix}-{run_num}"
        print(f"\n{'-'*90}\nRUN {run_num} / {total_runs} (Run ID: {runId})\n{'-'*90}")
        try:
            start_time = time.time()
            asyncio.run(run_sweep(promptList, batch_prefix , runId, concurrency_levels))
            elapsed = time.time() - start_time
            # [FIXED] Removed the undefined 'c' variable from this print statement
            print(f"\n******* COMPLETED RUN {runId}. Elapsed Time: {elapsed:.2f} seconds *************")
        except Exception as e:
            print(f"Phase failed: {e}")
            continue

    try:
        aggregate_multiple_runs_per_concurrency(base_run_prefix=batch_prefix, bucketName=BUCKET_NAME, mock_run=mock_run, expected_runs=total_runs)
    except Exception as e:
        print(f"Aggregation skipped due to error: {e}")

    # Optional: Send Insights
    try:
        generate_insights_from_aggregate(base_run_prefix=batch_prefix, bucketName=BUCKET_NAME, mock_run=mock_run)
    except Exception as e:
        print(f"Insights Generation skipped due to error: {e}")

    ############# Cleanup - Move all artifacts
    moved = move_batch_artifacts(batch_prefix, RESULT_DIR)
