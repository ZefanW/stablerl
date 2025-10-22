import base64
import os
import glob
import json
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from io import BytesIO

from PIL import Image
from typing import List, Dict, Any, Tuple
import torch.multiprocessing as mp
import torch
import numpy as np
import datasets
from transformers import AutoConfig, AutoTokenizer, AutoModel, AutoProcessor
from tqdm import tqdm


# =======================================================================================
# UTILITY AND MODEL FORWARD PASS (Your provided code, slightly adapted for clarity)
# =======================================================================================

@torch.inference_mode()
def get_response_logits(
        model: torch.nn.Module,
        processor: AutoProcessor,
        tokenizer: Any,
        msgs_list: List[List[Dict[str, Any]]],
        responses_ids: List[List[int]],
) -> List[Dict[str, torch.Tensor]]:
    """
    Calculates the full and chosen logits for a batch of response sequences given their prompts.
    (This is your provided function, kept as is)
    """
    if len(msgs_list) != len(responses_ids):
        raise ValueError("Batch size mismatch between 'msgs_list' and 'responses_ids'.")

    model.eval()
    device = next(model.parameters()).device  # More robust way to get device with device_map

    # 1. Prepare prompts and images using the processor's logic
    prompts_text_list = []
    images_list = []
    for msgs in msgs_list:
        copy_msgs = deepcopy(msgs)
        images = []
        for i, msg in enumerate(copy_msgs):
            content = msg["content"]
            if not isinstance(content, list):
                content = [content]

            cur_msgs = []
            for c in content:
                if isinstance(c, Image.Image):
                    images.append(c)
                    cur_msgs.append("(<image>./</image>)")
                elif isinstance(c, str):
                    cur_msgs.append(c)
            msg["content"] = "\n".join(cur_msgs)

        prompts_text_list.append(tokenizer.apply_chat_template(
            copy_msgs, tokenize=False, add_generation_prompt=True
        ))
        images_list.append(images)

    prompt_inputs = processor(
        text=prompts_text_list, images=images_list, return_tensors="pt", padding=True
    ).to(device)
    prompt_ids_list = prompt_inputs['input_ids']

    # 2. Prepare response IDs
    response_ids_list = responses_ids

    # 3. Combine prompt and response, and then pad the batch
    full_input_ids, full_attention_mask, max_len = [], [], 0
    for i in range(len(msgs_list)):
        prompt_len = prompt_inputs['attention_mask'][i].sum()
        current_prompt_ids = prompt_ids_list[i, :prompt_len]
        current_response_ids = torch.tensor(response_ids_list[i], dtype=torch.long, device=device)
        combined_ids = torch.cat([current_prompt_ids, current_response_ids], dim=0)
        full_input_ids.append(combined_ids)
        full_attention_mask.append(torch.ones_like(combined_ids))
        if len(combined_ids) > max_len: max_len = len(combined_ids)

    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    for i in range(len(msgs_list)):
        pad_len = max_len - len(full_input_ids[i])
        full_input_ids[i] = torch.nn.functional.pad(full_input_ids[i], (0, pad_len), value=pad_token_id)
        full_attention_mask[i] = torch.nn.functional.pad(full_attention_mask[i], (0, pad_len), value=0)

    # 4. Construct the final model input dictionary
    data = {
        "input_ids": torch.stack(full_input_ids),
        "attention_mask": torch.stack(full_attention_mask),
        "pixel_values": prompt_inputs.get('pixel_values'),
        "image_bound": prompt_inputs.get('image_bound'),
        "tgt_sizes": prompt_inputs.get('tgt_sizes'),
    }
    # For models that don't auto-create position_ids
    if 'position_ids' not in data:
        data['position_ids'] = torch.arange(max_len, device=device).unsqueeze(0).expand(len(msgs_list), -1)

    # 5. Perform a single forward pass
    outputs = model(data)
    all_logits = outputs.logits

    # 6 & 7. Slice logits and gather chosen logits for each item in the batch
    batch_results = []
    for i in range(len(msgs_list)):
        prompt_len = prompt_inputs['attention_mask'][i].sum()
        response_len = len(response_ids_list[i])
        start_idx = prompt_len - 1
        end_idx = start_idx + response_len
        response_logits = all_logits[i, start_idx:end_idx, :]
        response_ids_tensor = torch.tensor(response_ids_list[i], dtype=torch.long, device=device)
        chosen_logits = response_logits.gather(dim=1, index=response_ids_tensor.unsqueeze(-1)).squeeze(-1)
        batch_results.append({'logits': response_logits, 'chosen_logits': chosen_logits})

    return batch_results


# =======================================================================================
# CORE ANALYSIS FUNCTION (NEW MODULAR CODE)
# =======================================================================================

def analyze_penalty_effects(
        raw_logits_sequence: torch.Tensor,
        generated_token_ids: List[int],
        repetition_penalty: float = 1.0,
        frequency_penalty: float = 0.0,
) -> Dict[str, List[float]]:
    """
    Analyzes the effect of penalties on logits and log probabilities.

    Args:
        raw_logits_sequence (torch.Tensor): Tensor of shape [seq_len, vocab_size]
            containing the original, unpenalized logits for a generation.
        generated_token_ids (List[int]): The sequence of generated token IDs.
        repetition_penalty (float): The repetition penalty factor.
        frequency_penalty (float): The frequency penalty value.

    Returns:
        Dict[str, List[float]]: A dictionary containing lists of collected metrics:
        - 'top_8_logit_reductions': The amount by which logits of penalized top-8
          tokens were reduced.
        - 'chosen_token_logprob_changes': The change in log probability for the
          token that was actually generated at each step.
    """
    device = raw_logits_sequence.device
    seq_len = len(generated_token_ids)

    # Collectors for our metrics
    logit_reductions = []
    logprob_changes = []

    history_ids_counter = Counter()

    for t in range(seq_len):
        current_raw_logits = raw_logits_sequence[t]
        next_token_id = generated_token_ids[t]

        # Clone logits to apply penalties without affecting the original
        penalized_logits = current_raw_logits.clone()

        # --- Apply Penalties ---
        if history_ids_counter:
            # Repetition Penalty
            if repetition_penalty != 1.0:
                # From HuggingFace's implementation
                penalized_tokens = torch.tensor(list(history_ids_counter.keys()), device=device).long()
                # If logit > 0, score = score / penalty
                # If logit < 0, score = score * penalty
                penalized_logits[penalized_tokens] = torch.where(
                    penalized_logits[penalized_tokens] > 0,
                    penalized_logits[penalized_tokens] / repetition_penalty,
                    penalized_logits[penalized_tokens] * repetition_penalty,
                )

            # Frequency Penalty
            if frequency_penalty != 0.0:
                for token_id, count in history_ids_counter.items():
                    penalized_logits[token_id] -= frequency_penalty * count

        # --- Metric 1: Logit reduction for top-8 tokens ---
        top8_vals, top8_indices = torch.topk(current_raw_logits, 8)

        for i, token_id in enumerate(top8_indices):
            if token_id.item() in history_ids_counter:
                original_logit = top8_vals[i].item()
                penalized_logit = penalized_logits[token_id].item()
                reduction = original_logit - penalized_logit
                if reduction > 1e-6:  # Only record actual reductions
                    logit_reductions.append(reduction)

        # --- Metric 2: Logprob change for the chosen token ---
        # Use log_softmax for numerical stability
        original_logprobs = torch.nn.functional.log_softmax(current_raw_logits, dim=-1)
        penalized_logprobs = torch.nn.functional.log_softmax(penalized_logits, dim=-1)

        original_chosen_logprob = original_logprobs[next_token_id].item()
        penalized_chosen_logprob = penalized_logprobs[next_token_id].item()

        change = penalized_chosen_logprob - original_chosen_logprob
        # Only record if there was a penalty applied to this token
        if next_token_id in history_ids_counter:
            logprob_changes.append(change)

        # Update history for the next step
        history_ids_counter[next_token_id] += 1

    return {
        "top_8_logit_reductions": logit_reductions,
        "chosen_token_logprob_changes": logprob_changes,
    }


# =======================================================================================
# WORKER PROCESS FUNCTION (Simplified)
# =======================================================================================

def worker_process_batch(
        gpu_id: int,
        model_path: str,
        items_chunk: List[Dict[str, Any]],
        prompt_to_image_b64: Dict[str, str],
        batch_size: int,
        repetition_p: float,
        frequency_p: float
) -> Tuple[List[float], List[float]]:
    """
    Function executed by each worker. It now processes a simple list of items
    all belonging to the same original file.
    """
    torch.cuda.set_device(gpu_id)

    model = AutoModel.from_pretrained(model_path, torch_dtype=torch.bfloat16, trust_remote_code=True).to(
        f"cuda:{gpu_id}")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)

    all_logit_reductions, all_logprob_changes = [], []

    # The items_chunk is now the unit of work. We can add a progress bar here.
    for i in tqdm(
            range(0, len(items_chunk), batch_size),
            position=gpu_id,
            desc=f"Worker {gpu_id}",
            leave=False
    ):
        sub_batch = items_chunk[i:i + batch_size]
        prompts = [item['prompt'] for item in sub_batch]

        images = []
        for p in prompts:
            b64_string = prompt_to_image_b64.get(p)
            if b64_string:
                img_bytes = base64.b64decode(b64_string)
                images.append(Image.open(BytesIO(img_bytes)).convert("RGB"))
            else:
                images.append(None)

        responses_ids = [item['generated_token_ids'] for item in sub_batch]

        valid_indices = [idx for idx, img in enumerate(images) if img is not None]
        if not valid_indices: continue

        # Filter the lists to only include valid items
        valid_batch_msgs = [[{'role': 'user', 'content': [images[j], prompts[j]]}] for j in valid_indices]
        valid_responses_ids = [responses_ids[j] for j in valid_indices]

        try:
            logits_info_batch = get_response_logits(model, processor, tokenizer, valid_batch_msgs, valid_responses_ids)
            for j, logits_info in enumerate(logits_info_batch):
                analysis_results = analyze_penalty_effects(
                    logits_info['logits'], valid_responses_ids[j], repetition_p, frequency_p
                )
                all_logit_reductions.extend(analysis_results['top_8_logit_reductions'])
                all_logprob_changes.extend(analysis_results['chosen_token_logprob_changes'])
        except Exception as e:
            tqdm.write(f"[Worker-{gpu_id}] ERROR during forward pass: {e}")
            continue

    # Returns a simple tuple of results for this chunk
    return (all_logit_reductions, all_logprob_changes)


# =======================================================================================
# MAIN COORDINATOR SCRIPT (Corrected Parallelization Logic)
# =======================================================================================

def main(args):
    mp.set_start_method('spawn', force=True)

    print(f"[MAIN] Loading dataset and converting images to Base64...")
    image_dataset = datasets.load_from_disk(args.dataset_path)
    prompt_to_image_b64 = {}
    for item in tqdm(image_dataset, desc="Encoding images"):
        if item.get('images') and item['images'][0] is not None:
            image = item['images'][0]
            buffered = BytesIO()
            image.save(buffered, format="PNG")
            img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
            prompt_to_image_b64[item['problem']] = img_str

    print(f"[MAIN] Created Base64 mapping for {len(prompt_to_image_b64)} unique prompts.")

    print("[MAIN] Grouping result files by checkpoint...")
    # YOUR PATH LOGIC
    all_result_files = glob.glob(args.results_root_dir + '*.json')
    checkpoint_to_files = defaultdict(list)
    for f_path in all_result_files:
        # YOUR PATH LOGIC
        postfixes = str(f_path)[len(args.results_root_dir):]
        try:
            ckpt_name = '_'.join(postfixes.split('_')[1:-1])
            checkpoint_to_files[ckpt_name].append(f_path)
        except IndexError:
            print(f"[WARNING] Could not parse checkpoint name from file: {f_path}. Skipping.")
            continue

    print(f"[MAIN] Found {len(checkpoint_to_files)} checkpoints to process: {list(checkpoint_to_files.keys())}")

    for ckpt_name, file_list in checkpoint_to_files.items():
        print("=" * 80)
        print(f"[GROUP] Starting processing for checkpoint: {ckpt_name}")

        # YOUR PATH LOGIC
        model_path = args.converted_models_root_dir + f"_{ckpt_name}"
        if not os.path.isdir(model_path):
            print(f"[ERROR] Converted model directory not found: {model_path}. Skipping group.")
            continue

        # CORRECTED LOGIC: Loop through files and parallelize items WITHIN each file
        for result_file_path in file_list:
            # YOUR PATH LOGIC
            postfixes = str(result_file_path)[len(args.results_root_dir):]
            analysis_output_path = args.analysis_output_dir + f"_{postfixes}"
            if os.path.exists(analysis_output_path):
                print(f"  [SKIP] Analysis file already exists: {analysis_output_path}")
                continue

            print(f"\n  [TASK] Analyzing file: {postfixes}")
            with open(result_file_path, 'r', encoding='utf-8') as f:
                items_for_this_file = json.load(f)

            if not items_for_this_file:
                print("    File is empty, skipping.")
                continue

            penalty_info = postfixes.replace('.json', '').split('_')[-1]
            penalty_type_str = ''.join(filter(str.isalpha, penalty_info))
            penalty_value = float(''.join(filter(lambda c: c.isdigit() or c == '.', penalty_info)))
            repetition_p, frequency_p = (penalty_value, 0.0) if 'rep' in penalty_type_str else (1.0, penalty_value)

            num_gpus = torch.cuda.device_count()
            items_per_gpu = len(items_for_this_file) // num_gpus if num_gpus > 0 else len(items_for_this_file)

            worker_args = []
            for i in range(num_gpus):
                start_idx = i * items_per_gpu
                end_idx = None if i == num_gpus - 1 else (i + 1) * items_per_gpu
                chunk = items_for_this_file[start_idx:end_idx]
                if not chunk: continue
                worker_args.append(
                    (i, model_path, chunk, prompt_to_image_b64, args.batch_size, repetition_p, frequency_p))

            print(f"    Distributing {len(items_for_this_file)} items to {len(worker_args)} workers...")
            with mp.Pool(processes=len(worker_args)) as pool:
                # worker_outputs is now a list of tuples: [(reductions1, changes1), ...]
                worker_outputs = pool.starmap(worker_process_batch, worker_args)

            # Simplified aggregation
            total_reductions, total_changes = [], []
            for reductions, changes in worker_outputs:
                total_reductions.extend(reductions)
                total_changes.extend(changes)

            final_output = {
                "model_checkpoint": ckpt_name,
                "repetition_penalty": repetition_p,
                "frequency_penalty": frequency_p,
                "num_sequences_analyzed": len(items_for_this_file),
                "top_8_logit_reductions": total_reductions,
                "chosen_token_logprob_changes": total_changes,
            }
            # YOUR PATH LOGIC
            os.makedirs(os.path.dirname(args.analysis_output_dir), exist_ok=True)
            with open(analysis_output_path, 'w', encoding='utf-8') as f:
                json.dump(final_output, f, indent=4)
            print(f"  [SUCCESS] Aggregated analysis saved to {analysis_output_path}")

    print("\n[MAIN] All tasks complete.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Analyze penalty effects in parallel using data parallelism.")

    parser.add_argument('--converted_models_root_dir', type=str, default='/cephfs/shared/tmp_model/sft',
                        help="Root directory for converted HF model subfolders.")
    parser.add_argument('--dataset_path', type=str, default='/cephfs/shared/huggingface/rep_500',
                        help="Path to the original dataset for images.")
    parser.add_argument('--results_root_dir', type=str, default='/cephfs/shared/infer_outputs/minicpmv45_infer_sft/',
                        help="Directory with generation JSON files. MUST end with a slash.")
    parser.add_argument('--analysis_output_dir', type=str,
                        default='/cephfs/shared/analysis_results/actual_logits_penalty_analysis',
                        help="Directory to save analysis JSON outputs.")
    parser.add_argument('--batch_size', type=int, default=8, help="Per-GPU batch size for the forward pass.")

    args = parser.parse_args()
    main(args)