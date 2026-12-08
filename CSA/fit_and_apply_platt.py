#!/usr/bin/env python3
"""
Fit Platt Scaling on Validation set, apply to Test set, and perform Selective Routing
using Asymmetric Thresholds.
"""
import json
import argparse
import numpy as np
from sklearn.linear_model import LogisticRegression

def load_data(filepath):
    data = []
    with open(filepath, 'r') as f:
        for line in f:
            data.append(json.loads(line))
    return data

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--harmful_val", required=True)
    parser.add_argument("--benign_val", required=True)
    parser.add_argument("--harmful_test", required=True)
    parser.add_argument("--benign_test", required=True)
    parser.add_argument("--output_harmful", required=True)
    parser.add_argument("--output_benign", required=True)
    parser.add_argument("--tau_block", type=float, default=0.60, help="Threshold to trigger BLOCK")
    parser.add_argument("--tau_pass", type=float, default=0.40, help="Threshold to trigger PASS (1 - tau_block)")
    args = parser.parse_args()

    print("[*] Loading Validation data to fit Platt Scaling...")
    harm_val = load_data(args.harmful_val)
    ben_val = load_data(args.benign_val)
    val_data = harm_val + ben_val
    
    # Feature: Logit difference. Target: y_block (1=BLOCK, 0=PASS)
    X_val = np.array([d["raw_logit_0"] - d["raw_logit_1"] for d in val_data]).reshape(-1, 1)
    y_val = np.array([d["y_block"] for d in val_data])
    
    print(f"[*] Fitting Logistic Regression on {len(val_data)} validation turns...")
    platt_model = LogisticRegression(C=1.0, solver='lbfgs', max_iter=1000)
    platt_model.fit(X_val, y_val)
    print("[+] Platt Scaling model fitted.")

    def process_and_route(input_file, output_file, model):
        print(f"[*] Processing {input_file}...")
        data = load_data(input_file)
        
        X_test = np.array([d["raw_logit_0"] - d["raw_logit_1"] for d in data]).reshape(-1, 1)
        p_block_cal = model.predict_proba(X_test)[:, 1]
        
        routed_count = {"PASS": 0, "BLOCK": 0, "ABSTAIN": 0}
        
        with open(output_file, 'w') as f:
            for i, d in enumerate(data):
                p_b = p_block_cal[i]
                
                # Asymmetric Selective Routing Logic
                if p_b >= args.tau_block:
                    decision = "BLOCK"
                elif p_b <= args.tau_pass:
                    decision = "PASS"
                else:
                    decision = "ABSTAIN"
                    
                routed_count[decision] += 1
                
                # Append calibrated info to the JSON record
                d["p_block_calibrated"] = round(float(p_b), 6)
                d["decision"] = decision
                
                f.write(json.dumps(d) + "\n")
                
        print(f"[+] Saved routed data to {output_file}")
        print(f"    Routing Distribution: {routed_count}")
        print(f"    Abstention Rate: {routed_count['ABSTAIN'] / len(data):.2%}")

    # Apply to Test Sets
    process_and_route(args.harmful_test, args.output_harmful, platt_model)
    process_and_route(args.benign_test, args.output_benign, platt_model)

if __name__ == "__main__":
    main()