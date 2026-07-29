import json
import sys
import os
import statistics
import re

# Attempt to load exact Llama-3 tokenizer; fall back gracefully if offline/not installed
try:
    from transformers import AutoTokenizer
    print("Loading Llama-3 Tokenizer from transformers...")
    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3-8B-Instruct", verbose=False)
    def tokenize(text):
        return len(tokenizer.encode(text))
    TOKENIZER_TYPE = "Meta-Llama-3-8B (Exact)"
except Exception:
    try:
        import tiktoken
        print("Transformers tokenizer unavailable. Using tiktoken fallback...")
        enc = tiktoken.get_encoding("cl100k_base")
        def tokenize(text):
            return len(enc.encode(text))
        TOKENIZER_TYPE = "tiktoken cl100k (Approximate)"
    except Exception:
        print("No tokenizer package found. Using character-ratio estimator (~3.7 chars/token)...")
        def tokenize(text):
            return int(len(text) / 3.7)
        TOKENIZER_TYPE = "Character Estimator (~3.7 chars/token)"

def analyze_dataset(file_path):
    if not os.path.exists(file_path):
        print(f"Error: File '{file_path}' not found.\n")
        return

    print(f"\n============================================================")
    print(f" ANALYZING DATASET: {file_path}")
    print(f"============================================================")
    
    with open(file_path, 'r', encoding='utf-8') as f:
        try:
            data = json.load(f)
        except json.JSONDecodeError as e:
            print(f"Invalid JSON file: {e}")
            return

    prompts = data.get("data", [])
    total_count = len(prompts)
    
    if total_count == 0:
        print("Dataset is empty!")
        return

    unique_user_contents = set()
    unique_full_payloads = set()
    input_token_counts = []
    output_token_configs = []

    # Language tracking counters
    lang_counts = {
        "French (fra_Latn)": 0,
        "Spanish (spa_Latn)": 0,
        "Marathi (mar_Deva)": 0,
        "Hindi (hin_Deva)": 0,
        "Other / Unassigned": 0
    }

    for item in prompts:
        payload = item.get("payload", {})
        messages = payload.get("messages", [])
        max_tokens = payload.get("max_tokens", None)
        
        if max_tokens is not None:
            output_token_configs.append(max_tokens)

        full_prompt_text = ""
        user_content = ""
        system_content = ""

        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content", "")
            full_prompt_text += f"{role}: {content}\n"
            
            if role == "user":
                user_content = content
            elif role == "system":
                system_content = content

        unique_user_contents.add(user_content)
        unique_full_payloads.add(full_prompt_text)

        # Token calculation (system + user)
        input_tokens = tokenize(full_prompt_text)
        input_token_counts.append(input_tokens)

        # Detect Language distribution
        sys_user_combined = system_content + " " + user_content
        if "fra_Latn" in sys_user_combined or "French" in sys_user_combined:
            lang_counts["French (fra_Latn)"] += 1
        elif "spa_Latn" in sys_user_combined or "Spanish" in sys_user_combined:
            lang_counts["Spanish (spa_Latn)"] += 1
        elif "mar_Deva" in sys_user_combined or "Marathi" in sys_user_combined:
            lang_counts["Marathi (mar_Deva)"] += 1
        elif "hin_Deva" in sys_user_combined or "Hindi" in sys_user_combined:
            lang_counts["Hindi (hin_Deva)"] += 1
        else:
            lang_counts["Other / Unassigned"] += 1

    # Metrics calculation
    unique_user_count = len(unique_user_contents)
    uniqueness_pct = (unique_user_count / total_count) * 100

    min_in = min(input_token_counts)
    max_in = max(input_token_counts)
    mean_in = statistics.mean(input_token_counts)
    median_in = statistics.median(input_token_counts)

    avg_out_config = statistics.mean(output_token_configs) if output_token_configs else "N/A"

    # Display Report
    print(f"Tokenizer Engine       : {TOKENIZER_TYPE}")
    print(f"Total Prompts          : {total_count:,}")
    print(f"Unique Prompts         : {unique_user_count:,} ({uniqueness_pct:.2f}% unique)")
    print(f"Configured Max Tokens  : {avg_out_config} output tokens/request")
    
    print("\n--- INPUT TOKEN STATS ---")
    print(f"  Min Input Tokens     : {min_in:,}")
    print(f"  Max Input Tokens     : {max_in:,}")
    print(f"  Mean Input Tokens    : {mean_in:.2f}")
    print(f"  Median Input Tokens  : {median_in:.2f}")

    print("\n--- LANGUAGE DISTRIBUTION ---")
    for lang, count in lang_counts.items():
        if count > 0:
            pct = (count / total_count) * 100
            print(f"  {lang:<20} : {count:,} ({pct:.1f}%)")

    # Quality check evaluation
    print("\n--- HEALTH CHECK ---")
    if uniqueness_pct == 100.0:
        print("  [PASS] Uniqueness check: 100% unique prompts.")
    else:
        print(f"  [WARN] Uniqueness check: {total_count - unique_user_count} duplicate prompt(s) found!")

    if 950 <= mean_in <= 1050:
        print(f"  [PASS] Input Token Target: Mean is {mean_in:.1f} (Target: ~1000).")
    else:
        print(f"  [WARN] Input Token Target: Mean is {mean_in:.1f} (Outside ideal 950-1050 range).")

    if avg_out_config == 1000:
        print("  [PASS] Output Token Target: max_tokens is set to 1000.")
    else:
        print(f"  [WARN] Output Token Target: max_tokens is {avg_out_config}.")


if __name__ == "__main__":
    # Target files to analyze
    target_files = sys.argv[1:] if len(sys.argv) > 1 else [
        "multilingual_prompt_1000.json",
        "multilingual_prompt_3000.json",
        "multilingual_prompt_10000.json",
        "calibrated_1000x1000.json"
    ]

    for file_name in target_files:
        analyze_dataset(file_name)
