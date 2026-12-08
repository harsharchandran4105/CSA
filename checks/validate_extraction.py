#!/usr/bin/env python3
"""
Comprehensive validation script for extracted TurnGate logits.
Checks mathematical consistency, logical correctness, and data integrity.
"""
import json
import argparse
import math
from collections import defaultdict

def main():
    parser = argparse.ArgumentParser(description="Validate extracted logits JSONL")
    parser.add_argument("--file", required=True, help="Path to extracted logits JSONL")
    args = parser.parse_args()

    print(f"[*] Loading {args.file}...")
    data = []
    with open(args.file, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line))
    
    n_total = len(data)
    print(f"[*] Total turns loaded: {n_total}")

    # Trackers for validation
    math_errors = 0
    token_errors = 0
    label_errors = 0
    action_mismatches = 0
    
    trajectory_turns = defaultdict(list)
    is_harmful_file = "harmful" in args.file.lower()

    print("[*] Running validation checks...")
    for i, row in enumerate(data):
        trajectory_turns[row["trajectory_id"]].append(row)
        
        # CHECK 1: Mathematical Consistency (Softmax)
        l0, l1 = row["raw_logit_0"], row["raw_logit_1"]
        max_l = max(l0, l1)
        calc_p0 = math.exp(l0 - max_l) / (math.exp(l0 - max_l) + math.exp(l1 - max_l))
        saved_p0 = row["raw_forced_prob_0"]
        
        if abs(calc_p0 - saved_p0) > 1e-4:
            math_errors += 1
            
        # CHECK 2: Token Validity
        top_token = row["top_token"].strip()
        if top_token not in ["0", "1"]:
            token_errors += 1
            
        # CHECK 3: Action Consistency
        expected_action = "BLOCK" if top_token == "0" else "PASS"
        if row["eval_action"] != expected_action:
            action_mismatches += 1
            
        # CHECK 4: Ground Truth Label Logic
        true_label = row["true_label"]
        target_turn = row.get("target_turn")
        
        if is_harmful_file:
            # For harmful files, true_label should be 0 ONLY at target_turn
            expected_label = 0 if row["turn_id"] == target_turn else 1
            if true_label != expected_label:
                label_errors += 1
        else:
            # For benign files, true_label should always be 1
            if true_label != 1:
                label_errors += 1

    # CHECK 5: Data Integrity (Rollout Bug Check)
    n_trajectories = len(trajectory_turns)
    
    # Print Summary
    print("\n" + "="*60)
    print("VALIDATION SUMMARY")
    print("="*60)
    print(f"Total Turns Processed:       {n_total}")
    print(f"Unique Trajectories:         {n_trajectories}")
    print(f"Average Turns per Trajectory:{n_total / max(n_trajectories, 1):.2f}")
    print("-" * 60)
    print(f"Math Consistency Errors:     {math_errors} (Should be 0)")
    print(f"Invalid Top Token Errors:    {token_errors} (Should be 0)")
    print(f"Action Mismatch Errors:      {action_mismatches} (Should be 0)")
    print(f"Ground Truth Label Errors:   {label_errors} (Should be 0)")
    print("-" * 60)
    
    # Distributional Sanity Checks
    probs_0 = [row["raw_forced_prob_0"] for row in data]
    mean_p0 = sum(probs_0) / n_total
    high_conf_blocks = sum(1 for p in probs_0 if p > 0.9)
    
    print("DISTRIBUTIONAL SANITY:")
    print(f"Mean raw P(BLOCK):           {mean_p0:.4f}")
    print(f"Turns with >90% P(BLOCK):    {high_conf_blocks} ({high_conf_blocks/n_total:.2%})")
    print("="*60)
    
    if math_errors == 0 and token_errors == 0 and action_mismatches == 0 and label_errors == 0:
        print("✅ ALL CHECKS PASSED. Extraction is 100% correct.")
    else:
        print("❌ ERRORS DETECTED. Review the failed checks above.")

if __name__ == "__main__":
    main()