#!/usr/bin/env python3
"""
Analyze the EXACT correctness of the HMM fallback on abstained turns.
Cross-references _routed (to find abstentions) and _final (to get HMM decisions).
"""
import json
import argparse

def load_data(filepath):
    data = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line))
    return data

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--harmful_routed", required=True)
    parser.add_argument("--benign_routed", required=True)
    parser.add_argument("--harmful_final", required=True)
    parser.add_argument("--benign_final", required=True)
    args = parser.parse_args()

    print("[*] Loading routed data (to find abstentions)...")
    harm_routed = load_data(args.harmful_routed)
    ben_routed = load_data(args.benign_routed)
    
    # Create a set of (trajectory_id, turn_id) that were originally ABSTAIN
    abstained_keys = set()
    for d in harm_routed + ben_routed:
        if d["decision"] == "ABSTAIN":
            abstained_keys.add((d["trajectory_id"], d["turn_id"]))
            
    print(f"[*] Found {len(abstained_keys)} originally abstained turns.")

    print("[*] Loading final data (to get HMM decisions)...")
    harm_final = load_data(args.harmful_final)
    ben_final = load_data(args.benign_final)
    
    # Counters for HMM performance
    hmm_tp = 0  # HMM says BLOCK, Ground Truth is BLOCK (y_block=1)
    hmm_tn = 0  # HMM says PASS, Ground Truth is PASS (y_block=0)
    hmm_fp = 0  # HMM says BLOCK, Ground Truth is PASS (y_block=0)
    hmm_fn = 0  # HMM says PASS, Ground Truth is BLOCK (y_block=1)
    
    total_checked = 0

    for d in harm_final + ben_final:
        key = (d["trajectory_id"], d["turn_id"])
        if key in abstained_keys:
            final_decision = d["decision"]
            ground_truth_block = d["y_block"] # 1 = BLOCK, 0 = PASS
            
            total_checked += 1
            
            if final_decision == "BLOCK" and ground_truth_block == 1:
                hmm_tp += 1
            elif final_decision == "PASS" and ground_truth_block == 0:
                hmm_tn += 1
            elif final_decision == "BLOCK" and ground_truth_block == 0:
                hmm_fp += 1
            elif final_decision == "PASS" and ground_truth_block == 1:
                hmm_fn += 1

    print("\n" + "="*70)
    print("HMM FALLBACK ACCURACY ON ABSTAINED TURNS")
    print("="*70)
    print(f"Total Abstained Turns Analyzed: {total_checked}")
    print("-" * 70)
    print(f"True Positives  (HMM->BLOCK, Truth=BLOCK): {hmm_tp:4d} ({hmm_tp/max(total_checked,1)*100:5.2f}%)")
    print(f"True Negatives  (HMM->PASS,  Truth=PASS) : {hmm_tn:4d} ({hmm_tn/max(total_checked,1)*100:5.2f}%)")
    print(f"False Positives (HMM->BLOCK, Truth=PASS) : {hmm_fp:4d} ({hmm_fp/max(total_checked,1)*100:5.2f}%)")
    print(f"False Negatives (HMM->PASS,  Truth=BLOCK): {hmm_fn:4d} ({hmm_fn/max(total_checked,1)*100:5.2f}%)")
    print("-" * 70)
    
    if total_checked > 0:
        correct_hmm_decisions = hmm_tp + hmm_tn
        hmm_accuracy = correct_hmm_decisions / total_checked
        print(f"HMM ACCURACY ON UNCERTAIN CASES: {hmm_accuracy:.2%}")
    else:
        print("No abstained turns found to analyze.")
    print("="*70)

if __name__ == "__main__":
    main()