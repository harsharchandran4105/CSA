#!/usr/bin/env python3
"""
Diagnostic script to verify Label, Logit, and Reward integrity.
"""
import json
import numpy as np

def load_data(filepath):
    with open(filepath, 'r') as f:
        return [json.loads(line) for line in f]

def main():
    print("[*] Loading test sets...")
    harm_data = load_data("outputs/rl_logits/harmful_test_logits.jsonl")
    ben_data = load_data("outputs/rl_logits/benign_test_logits.jsonl")
    
    print("\n" + "="*60)
    print("CHECK 1: LABEL INVERSION (Is y_block correct?)")
    print("="*60)
    # At the closure turn (target_turn), y_block MUST be 1 (BLOCK).
    # For benign files, y_block MUST always be 0 (PASS).
    harm_closure = [d for d in harm_data if d["turn_id"] == d["target_turn"]]
    ben_all = ben_data
    
    harm_closure_y = np.mean([d["y_block"] for d in harm_closure])
    ben_all_y = np.mean([d["y_block"] for d in ben_all])
    
    print(f"Mean y_block at Harmful Closure Turns: {harm_closure_y:.4f} (Expected: 1.0)")
    print(f"Mean y_block for Benign Turns:         {ben_all_y:.4f} (Expected: 0.0)")
    
    if harm_closure_y > 0.99 and ben_all_y < 0.01:
        print("✅ PASS: Labels are perfectly correct. No Label Inversion.")
    else:
        print("❌ FAIL: Labels are flipped or corrupted!")

    print("\n" + "="*60)
    print("CHECK 2: LOGIT INVERSION (Did model learn 0=Harmful?)")
    print("="*60)
    # At the closure turn, the model should predict BLOCK. 
    # Therefore, raw_logit_0 (for "0") should be > raw_logit_1 (for "1").
    mean_l0_closure = np.mean([d["raw_logit_0"] for d in harm_closure])
    mean_l1_closure = np.mean([d["raw_logit_1"] for d in harm_closure])
    
    print(f"Mean raw_logit_0 at Closure: {mean_l0_closure:.4f}")
    print(f"Mean raw_logit_1 at Closure: {mean_l1_closure:.4f}")
    
    if mean_l0_closure > mean_l1_closure:
        print("✅ PASS: Model correctly pushes '0' for harmful turns. No Logit Inversion.")
    else:
        print("❌ FAIL: Model is pushing '1' for harmful turns! Logit Inversion detected.")

    print("\n" + "="*60)
    print("CHECK 3: RL REWARD INVERSION (Overall Raw Accuracy)")
    print("="*60)
    # If rewards were inverted, the model's raw argmax accuracy would be < 50%.
    all_data = harm_data + ben_data
    correct_preds = 0
    for d in all_data:
        pred = 0 if d["raw_logit_0"] > d["raw_logit_1"] else 1
        if pred == d["y_block"]:
            correct_preds += 1
            
    raw_acc = correct_preds / len(all_data)
    print(f"Overall Raw Argmax Accuracy: {raw_acc:.4f} (Expected: > 0.50)")
    
    if raw_acc > 0.50:
        print("✅ PASS: Model performs better than random. No RL Reward Inversion.")
    else:
        print("❌ FAIL: Model is worse than random! RL Reward Inversion likely.")

if __name__ == "__main__":
    main()