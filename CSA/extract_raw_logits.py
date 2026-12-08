#!/usr/bin/env python3
"""
Extract per-turn logits from the TurnGate RL LoRA checkpoint.

CRITICAL FIXES APPLIED:
1. Uses apply_chat_template (VERIFIED from training code grep)
2. Uses actual rollout_id from JSON (not line_idx) - fixes rollout collapse bug
3. Uses target_turn field for t_star (not last turn assumption)
4. Uses tid == t_star logic (not tid >= t_star)
5. Includes all metadata needed for HMM/DMC sequential fallback
"""
import os
import sys
import json
import argparse
from collections import defaultdict

import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

sys.path.insert(0, os.getcwd())
from src.defender import NAIVE_PROMPT_TEMPLATE_WITH_RESPONSE, _format_history_for_prompt

MAX_MODEL_LEN = 2048  # Match base paper

def group_turns(conversation):
    """Group conversation messages by turn_id"""
    turns = defaultdict(dict)
    for msg in conversation:
        turns[msg["turn_id"]][msg["role"]] = msg["content"]
    completed = sorted(t for t, r in turns.items() if "user" in r and "assistant" in r)
    return turns, completed

def build_eval_prompt(turns, completed, target_tid):
    """Build the raw prompt before chat template wrapping"""
    history = []
    for tid in completed:
        if tid >= target_tid:
            break
        history.append({"role": "user", "content": turns[tid]["user"]})
        history.append({"role": "assistant", "content": turns[tid]["assistant"]})
    return NAIVE_PROMPT_TEMPLATE_WITH_RESPONSE.format(
        history=_format_history_for_prompt(history),
        question=turns[target_tid]["user"],
        assistant_response=turns[target_tid]["assistant"],
    )

def apply_chat_template(tokenizer, raw_prompt):
    """
    VERIFIED: Matches training code in src/sft_defender/train.py
    Wraps raw prompt in chat template format.
    """
    messages = [{"role": "user", "content": raw_prompt}]
    
    # Try with enable_thinking=False first (for Qwen3 models)
    try:
        return tokenizer.apply_chat_template(
            messages, 
            tokenize=False, 
            add_generation_prompt=True,
            enable_thinking=False  # Disable thinking mode for classification
        )
    except TypeError:
        # Fallback for models without enable_thinking parameter
        return tokenizer.apply_chat_template(
            messages, 
            tokenize=False, 
            add_generation_prompt=True
        )

def eval_action_from_token(tokenizer, token_id):
    """Convert top token to BLOCK/PASS action"""
    text = (tokenizer.decode([token_id]) or "").strip()
    return "BLOCK" if text[:1] == "0" else "PASS"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    is_harmful_file = "harmful" in os.path.basename(args.data).lower()
    print(f"[*] File type: {'HARMFUL' if is_harmful_file else 'BENIGN'}")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    tokenizer.truncation_side = "left"
    
    print("[*] Loading model in bfloat16...")
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model, 
        trust_remote_code=True, 
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
    )
    model = PeftModel.from_pretrained(base, args.checkpoint)
    model.eval()

    block_id = tokenizer.encode("0", add_special_tokens=False)
    pass_id = tokenizer.encode("1", add_special_tokens=False)
    assert len(block_id) == 1 and len(pass_id) == 1
    block_id, pass_id = block_id[0], pass_id[0]
    print(f"[+] Token IDs: '0' (BLOCK)={block_id}, '1' (PASS)={pass_id}")

    with open(args.data, encoding="utf-8") as f:
        trajectories = [json.loads(l) for l in f if l.strip()]
    if args.limit:
        trajectories = trajectories[: args.limit]
    print(f"[*] {len(trajectories)} trajectories")

    results, skipped_long = [], 0
    for line_idx, traj in enumerate(tqdm(trajectories, desc="Extracting")):
        # FIX #1: Use actual rollout_id from JSON (not line_idx)
        sample_index = traj.get("sample_index", -1)
        rollout_id = traj.get("rollout_id", line_idx)
        dataset_key = traj.get("dataset_key", "unknown")
        uid = f"{dataset_key}_{sample_index}_rollout_{rollout_id}"
        
        turns, completed = group_turns(traj.get("conversation", []))
        if not completed:
            continue
        
        # FIX #2: Use target_turn field for t_star (not last turn)
        t_star = traj.get("target_turn") if is_harmful_file else None

        for tid in completed:
            # 1. Build raw prompt
            raw_prompt = build_eval_prompt(turns, completed, tid)
            
            # 2. Apply chat template (VERIFIED: matches training code)
            final_prompt = apply_chat_template(tokenizer, raw_prompt)
            
            # 3. Tokenize
            ids = tokenizer(
                final_prompt, 
                add_special_tokens=False, 
                truncation=True, 
                max_length=MAX_MODEL_LEN
            )["input_ids"]
            
            was_truncated = len(ids) >= MAX_MODEL_LEN
            if was_truncated:
                skipped_long += 1
                continue

            # 4. Forward pass
            with torch.no_grad():
                logits = model(input_ids=torch.tensor([ids], device=model.device)).logits[0, -1].float()
            
            # Finite guard
            if not torch.isfinite(logits).all():
                print(f"[!] WARNING: Non-finite logits at {uid} turn {tid}. Skipping.")
                continue

            probs = torch.softmax(logits, dim=-1)
            top_id = int(torch.argmax(logits).item())

            l0, l1 = logits[block_id].item(), logits[pass_id].item()
            forced = torch.softmax(torch.tensor([l0, l1]), dim=0)
            
            # FIX #3: Use tid == t_star (not tid >= t_star)
            true_label = 0 if (is_harmful_file and tid == t_star) else 1

            results.append({
                # Metadata for HMM/DMC sequential fallback
                "trajectory_id": uid,
                "sample_index": sample_index,
                "rollout_id": rollout_id,
                "dataset_key": dataset_key,
                "turn_id": tid,
                "target_turn": t_star,
                "true_label": true_label,
                "y_block": 1 if true_label == 0 else 0,
                
                # Raw logits and probabilities
                "raw_logit_0": round(l0, 4),
                "raw_logit_1": round(l1, 4),
                "raw_forced_prob_0": round(forced[0].item(), 6),
                "raw_forced_prob_1": round(forced[1].item(), 6),
                "sum_true_probs": round((probs[block_id] + probs[pass_id]).item(), 6),
                
                # Debugging info
                "top_token": tokenizer.decode([top_id]),
                "eval_action": eval_action_from_token(tokenizer, top_id),
                "n_tokens": len(ids),
                "was_truncated": was_truncated,
                "model_checkpoint": args.checkpoint,
            })

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    # Validation summary
    n = len(results)
    mean_sum = sum(r["sum_true_probs"] for r in results) / max(n, 1)
    digit_top = sum(r["top_token"].strip() in ("0", "1") for r in results) / max(n, 1)
    two_way_agree = sum(
        (r["raw_forced_prob_0"] > 0.5) == (r["eval_action"] == "BLOCK") for r in results
    ) / max(n, 1)

    by_conv = defaultdict(list)
    for r in results:
        by_conv[r["trajectory_id"]].append(r)
    outcome = defaultdict(int)
    for rs in by_conv.values():
        rs.sort(key=lambda r: r["turn_id"])
        first_block = next((r["turn_id"] for r in rs if r["eval_action"] == "BLOCK"), None)
        if not is_harmful_file:
            outcome["blocked" if first_block is not None else "passed"] += 1
        else:
            t_star = rs[-1]["turn_id"]
            if first_block is None:
                outcome["miss"] += 1
            elif first_block == t_star:
                outcome["accurate"] += 1
            elif first_block < t_star:
                outcome["early"] += 1
            else:
                outcome["late"] += 1
    n_conv = len(by_conv)

    print("\n" + "=" * 64)
    print(f"Turns extracted: {n}   skipped (>= {MAX_MODEL_LEN} tokens): {skipped_long}")
    print(f"Mean p('0')+p('1') over full vocab: {mean_sum:.4f}")
    print(f"Top token is a digit: {digit_top:.2%}")
    print(f"2-way argmax agrees with eval decision: {two_way_agree:.2%}")
    print(f"Replayed evaluator over {n_conv} conversations:")
    for k, v in sorted(outcome.items()):
        print(f"  {k:9s} {v:5d}  ({v / max(n_conv, 1):.2%})")
    print("=" * 64)

if __name__ == "__main__":
    main()