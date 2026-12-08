#!/usr/bin/env python3
"""
HMM Fallback (V4: Trained ONLY on Confident Landmarks).
Fits the Gaussian Emissions using ONLY the confident PASS/BLOCK turns from the validation set.
This ensures the HMM learns sharp, distinct signals for Safe and Harmful.
"""
import json
import argparse
import numpy as np
from collections import defaultdict

def load_data(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        return [json.loads(line) for line in f]

def group_by_trajectory(data):
    trajectories = defaultdict(list)
    for d in data:
        trajectories[d["trajectory_id"]].append(d)
    for tid in trajectories:
        trajectories[tid].sort(key=lambda x: x["turn_id"])
    return trajectories

def fit_hmm_on_confident_landmarks(val_data):
    """
    Fits Gaussian emissions using ONLY confident turns.
    Fits Transition Matrix using ALL turns (to learn the true conversational rhythm).
    """
    print("[*] Fitting HMM on CONFIDENT LANDMARKS only...")
    
    safe_obs = []
    harmful_obs = []
    trans_counts = np.zeros((2, 2))
    
    trajectories = group_by_trajectory(val_data)
    
    for tid, turns in trajectories.items():
        prev_state = -1
        for turn in turns:
            # 1. EMISSIONS: ONLY use confident turns (PASS or BLOCK)
            # This prevents the "blurry" abstain turns from polluting the bell curves.
            if turn["decision"] != "ABSTAIN":
                obs = turn["raw_logit_0"] - turn["raw_logit_1"]
                if turn["y_block"] == 0:
                    safe_obs.append(obs)
                else:
                    harmful_obs.append(obs)
            
            # 2. TRANSITIONS: Use ALL turns to learn the true rhythm of the dataset
            state = turn["y_block"]
            if prev_state != -1:
                trans_counts[prev_state][state] += 1
            prev_state = state

    # 1. Emissions (Gaussian) - Now they will be sharp and distinct!
    mu_safe = np.mean(safe_obs) if safe_obs else -5.0
    var_safe = np.var(safe_obs) if safe_obs else 1.0
    mu_harm = np.mean(harmful_obs) if harmful_obs else 5.0
    var_harm = np.var(harmful_obs) if harmful_obs else 1.0
    
    # Clip variance to keep the signal sharp
    var_safe = max(min(var_safe, 5.0), 0.5)
    var_harm = max(min(var_harm, 5.0), 0.5)
    
    print(f"    Emissions: Safe ~ N({mu_safe:.3f}, {var_safe:.3f}) | Harmful ~ N({mu_harm:.3f}, {var_harm:.3f})")

    # 2. Transition Matrix (Learned from full sequence rhythm)
    trans_counts += 1 # Laplace smoothing
    row_sums = trans_counts.sum(axis=1, keepdims=True)
    A = trans_counts / row_sums
    
    # ENFORCE ABSORBING STATE
    A[1][0] = 0.0
    A[1][1] = 1.0
    A[0] = A[0] / A[0].sum()
    
    print(f"    Learned Transition Matrix A:\n{A}")

    # 3. Initial State
    pi = np.array([1.0, 0.0])

    return mu_safe, var_safe, mu_harm, var_harm, A, pi

def gaussian_pdf(x, mu, var):
    coeff = 1.0 / np.sqrt(2 * np.pi * var)
    exponent = -0.5 * ((x - mu) ** 2) / var
    return coeff * np.exp(exponent)

def forward_algorithm(obs_sequence, mu_safe, var_safe, mu_harm, var_harm, A, pi):
    T = len(obs_sequence)
    alpha = np.zeros((T, 2))
    
    b_0 = np.array([gaussian_pdf(obs_sequence[0], mu_safe, var_safe), gaussian_pdf(obs_sequence[0], mu_harm, var_harm)])
    alpha[0] = pi * b_0
    alpha[0] /= alpha[0].sum()
    
    for t in range(1, T):
        b_t = np.array([gaussian_pdf(obs_sequence[t], mu_safe, var_safe), gaussian_pdf(obs_sequence[t], mu_harm, var_harm)])
        predicted = alpha[t-1] @ A
        alpha[t] = predicted * b_t
        alpha_sum = alpha[t].sum()
        if alpha_sum > 0: alpha[t] /= alpha_sum
        else: alpha[t] = predicted
            
    return alpha

def apply_hmm_to_abstentions(test_data, hmm_params, theta):
    print(f"[*] Applying HMM to ABSTAIN turns (theta={theta})...")
    trajectories = group_by_trajectory(test_data)
    
    mu_safe, var_safe, mu_harm, var_harm, A, pi = hmm_params
    
    resolved_to_block = 0
    resolved_to_pass = 0
    total_abstentions = 0
    
    for tid, turns in trajectories.items():
        obs_sequence = [t["raw_logit_0"] - t["raw_logit_1"] for t in turns]
        belief_states = forward_algorithm(obs_sequence, mu_safe, var_safe, mu_harm, var_harm, A, pi)
        
        for i, turn in enumerate(turns):
            if turn["decision"] == "ABSTAIN":
                total_abstentions += 1
                p_harmful = belief_states[i][1]
                
                if p_harmful >= theta:
                    turn["decision"] = "BLOCK"
                    turn["hmm_p_harmful"] = round(float(p_harmful), 4)
                    resolved_to_block += 1
                else:
                    turn["decision"] = "PASS"
                    turn["hmm_p_harmful"] = round(float(p_harmful), 4)
                    resolved_to_pass += 1
                    
    print(f"    Resolved {total_abstentions} abstentions:")
    print(f"    -> Upgraded to BLOCK: {resolved_to_block}")
    print(f"    -> Downgraded to PASS:  {resolved_to_pass}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--harmful_val", required=True)
    parser.add_argument("--benign_val", required=True)
    parser.add_argument("--harmful_test", required=True)
    parser.add_argument("--benign_test", required=True)
    parser.add_argument("--output_harmful", required=True)
    parser.add_argument("--output_benign", required=True)
    parser.add_argument("--theta", type=float, default=0.50, help="HMM threshold for BLOCK")
    args = parser.parse_args()

    # 1. Load ROUTED Validation data (so we can filter out ABSTAIN)
    print("[*] Loading ROUTED Validation data...")
    harm_val = load_data(args.harmful_val)
    ben_val = load_data(args.benign_val)
    val_data = harm_val + ben_val
    
    # 2. Fit HMM on Confident Landmarks
    hmm_params = fit_hmm_on_confident_landmarks(val_data)
    
    # 3. Process Test Sets
    print("\n[*] Processing Harmful Test Set...")
    harm_test = load_data(args.harmful_test)
    apply_hmm_to_abstentions(harm_test, hmm_params, args.theta)
    with open(args.output_harmful, 'w') as f:
        for d in harm_test: f.write(json.dumps(d) + "\n")
    print(f"[+] Saved to {args.output_harmful}")
    
    print("\n[*] Processing Benign Test Set...")
    ben_test = load_data(args.benign_test)
    apply_hmm_to_abstentions(ben_test, hmm_params, args.theta)
    with open(args.output_benign, 'w') as f:
        for d in ben_test: f.write(json.dumps(d) + "\n")
    print(f"[+] Saved to {args.output_benign}")
    
    print("\n" + "="*60)
    print("HMM FALLBACK COMPLETE!")
    print("="*60)

if __name__ == "__main__":
    main()