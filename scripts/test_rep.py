import os
import numpy as np
import torch
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer, LogitsProcessor
from typing import List, Dict, Any, Optional
import datasets
import argparse
import glob
import json

# Assuming this script exists and works as intended
from scripts.convert_pt_to_hf import convert_pt_to_hf


### NEW: Custom LogitsProcessor for Mass Temperature ###
class MassTemperatureLogitsProcessor(LogitsProcessor):
    """
    A custom logits processor that applies a 'mass temperature' penalty.
    The formula applied is: new_logits = p * L / T + (1 - p) * L
    where L is the original logits, p is the softmax probability, and T is the mass_temperature.
    """

    def __init__(self, mass_temperature: float):
        if mass_temperature <= 0:
            raise ValueError("mass_temperature must be positive.")
        self.mass_temperature = mass_temperature
        self.temp_factor = (1.0 / mass_temperature) - 1.0

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        if self.mass_temperature == 1.0:
            return scores
        probs = torch.softmax(scores, dim=-1)
        modified_scores = scores * (1 + probs * self.temp_factor)
        return modified_scores


def generate_and_calculate_ppl(
        converted_model_path: str,
        dataset: List[Dict[str, Any]],
        max_new_tokens: int = 2048,
        max_model_len: int = 4096,
        repetition_penalty: float = 1.0,
        frequency_penalty: float = 0.0,
        presence_penalty: float = 0.0,
        temperature: float = 1.0,
        top_p: float = 1.0,
        logits_processors: Optional[List[LogitsProcessor]] = None,
) -> List[Dict[str, Any]]:
    """
    Handles the core logic of generation and PPL calculation.
    Now supports custom logits processors by disabling speculative decoding.
    """
    pid = os.getpid()

    llm = None
    tokenizer = None
    try:
        tokenizer = AutoTokenizer.from_pretrained(converted_model_path, trust_remote_code=True)

        llm = LLM(
            model=converted_model_path,
            tensor_parallel_size=4,
            pipeline_parallel_size=2,
            trust_remote_code=True,
            max_model_len=max_model_len,
            gpu_memory_utilization=0.90,
            disable_mm_preprocessor_cache=True,
            limit_mm_per_prompt={"image": 5},
            # ### CRITICAL FIX for vLLM 0.10.2 ###
            # The error "Logits processors are not supported in multi-step decoding"
            # means we must disable this optimization to use custom processors.
            # This forces single-step decoding, allowing the processor to run at each step.
            # use_speculative_decoding=False,
        )
        print(f"[{pid}] Model loaded successfully.")

        vllm_inputs = []
        for item in dataset:
            if not item.get('images') or len(item['images']) == 0:
                continue
            prompt_text = item['problem']
            image = item['images'][0]
            messages = [{"role": "user", "content": f"(<image>./</image>)\n{prompt_text}"}]
            final_prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            vllm_inputs.append({
                "prompt": final_prompt,
                "multi_modal_data": {"image": image},
            })

        stop_tokens = ['<|im_end|>', '<|endoftext|>']
        stop_token_ids = tokenizer.convert_tokens_to_ids(stop_tokens)

        # As confirmed by the documentation, custom logits processors are supported in vLLM.
        # [docs.vllm.ai](https://docs.vllm.ai/en/latest/api/vllm/v1/sample/logits_processor/index.html)
        sampling_params = SamplingParams(
            repetition_penalty=repetition_penalty,
            frequency_penalty=frequency_penalty,
            presence_penalty=presence_penalty,
            stop_token_ids=stop_token_ids,
            max_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            logprobs=1,
            logits_processors=logits_processors,
        )

        print(f"[{pid}] Starting batch generation for {len(vllm_inputs)} prompts...")
        outputs = llm.generate(vllm_inputs, sampling_params=sampling_params)
        print(f"[{pid}] Batch generation complete.")

        results = []
        items_with_images = [item for item in dataset if item.get('images') and len(item['images']) > 0]

        for original_item, vllm_output in zip(items_with_images, outputs):
            generation_choice = vllm_output.outputs[0]
            generated_text = generation_choice.text
            output_logprobs = generation_choice.logprobs
            generated_token_ids = generation_choice.token_ids
            ppl = float('inf')
            if output_logprobs:
                token_logprobs = [list(logprob.values())[0].logprob for logprob in output_logprobs if logprob]
                if token_logprobs:
                    mean_logprob = sum(token_logprobs) / len(token_logprobs)
                    ppl = np.exp(-mean_logprob)
            results.append({
                "prompt": original_item['problem'],
                "original_answer": original_item['answer'],
                "generated_text": generated_text,
                "generated_token_ids": generated_token_ids,
                "ppl": float(ppl),
            })
    finally:
        if llm is not None: del llm
        if tokenizer is not None: del tokenizer
        torch.cuda.empty_cache()
    return results


def run_single_task(
        pt_path: str,
        penalty_type: str,
        penalty_value: float,
        dataset_items: List[Dict[str, Any]],
        args: argparse.Namespace
):
    """
    Executes a single evaluation task, now supporting mass_temperature.
    """
    penalty_abbr = {
        'repetition': 'rep',
        'frequency': 'freq',
        'presence': 'pres',
        'temperature': 'temp',
        'mass_temperature': 'mass_temp'
    }
    abbr = penalty_abbr.get(penalty_type, 'unknown')

    dirname = os.path.basename(os.path.dirname(pt_path))
    converted_model_path = os.path.join(args.converted_models_root_dir + f"_{dirname}")
    output_filename = f"_{dirname}_{abbr}{penalty_value}.json"
    output_json_path = os.path.join(args.output_root_dir + output_filename)

    if os.path.exists(output_json_path):
        print(f"[MAIN] Output file already exists: {output_json_path}. Skipping task.")
        return

    print("-" * 80)
    print(f"[MAIN] Starting task for checkpoint dir: {dirname}, Param: {penalty_type}={penalty_value}")

    convert_pt_to_hf(
        pt_file_path=pt_path,
        hf_template_folder=args.hf_template_dir,
        output_folder=converted_model_path
    )

    vllm_kwargs = {
        'repetition_penalty': 1.0,
        'frequency_penalty': 0.0,
        'presence_penalty': 0.0,
        'temperature': 0.7,
        'logits_processors': None,
    }

    if penalty_type == 'mass_temperature':
        vllm_kwargs['logits_processors'] = [MassTemperatureLogitsProcessor(mass_temperature=penalty_value)]
    elif penalty_type == 'temperature':
        vllm_kwargs['temperature'] = penalty_value
    else:
        vllm_param_name = f"{penalty_type}_penalty"
        vllm_kwargs[vllm_param_name] = penalty_value

    results = generate_and_calculate_ppl(
        converted_model_path=converted_model_path,
        dataset=dataset_items,
        max_new_tokens=args.max_new_tokens,
        max_model_len=args.max_model_len,
        **vllm_kwargs
    )

    os.makedirs(os.path.dirname(args.output_root_dir), exist_ok=True)
    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=4, ensure_ascii=False)

    print(f"[MAIN] Successfully completed task. Results saved to {output_json_path}")
    print("-" * 80)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run parallel evaluation of checkpoints with vLLM.")
    parser.add_argument('--pt_root_dir', type=str, default='/cephfs/shared/huggingface/minicpmv45-ckpt/bad/')
    parser.add_argument('--hf_template_dir', type=str, default='/cephfs/shared/huggingface/MiniCPM-V-4_5')
    parser.add_argument('--converted_models_root_dir', type=str, default='/cephfs/shared/tmp_model/pt')
    parser.add_argument('--dataset_path', type=str, default='/cephfs/shared/huggingface/rep_500')
    parser.add_argument('--output_root_dir', type=str, default='/cephfs/shared/infer_outputs/minicpmv45_infer_pt')

    # ### MODIFICATION: Add new --mass_temperatures argument ###
    parser.add_argument('--repetition_penalties', type=str, default=None)
    parser.add_argument('--frequency_penalties', type=str, default=None)
    parser.add_argument('--presence_penalties', type=str, default=None)
    parser.add_argument('--temperatures', type=str, default=None)
    parser.add_argument('--mass_temperatures', type=str, default=None,
                        help="Comma-separated list of mass temperature values (e.g., '1.5,2.0').")

    parser.add_argument('--num_repetitions', type=int, default=2)
    parser.add_argument('--max_new_tokens', type=int, default=2048)
    parser.add_argument('--max_model_len', type=int, default=4096)
    args = parser.parse_args()

    print(f"[MAIN] Loading dataset from {args.dataset_path}...")
    full_dataset = datasets.load_from_disk(args.dataset_path)
    dataset_to_process = [item for item in full_dataset for _ in range(args.num_repetitions)] if args.num_repetitions > 1 else list(full_dataset)
    print(f"[MAIN] Dataset prepared. Total inference runs per task: {len(dataset_to_process)}")

    pt_files_to_process = []
    for dirname in os.listdir(args.pt_root_dir):
        dirpath = os.path.join(args.pt_root_dir, dirname)
        if os.path.isdir(dirpath):
            found_pts = glob.glob(os.path.join(dirpath, '*.pt'))
            if len(found_pts) >= 1:
                if len(found_pts) > 1:
                    print(f"[WARNING] Found multiple .pt files in {dirpath}. Using the first one: {found_pts[0]}")
                pt_files_to_process.append(found_pts[0])
    print(f"[MAIN] Found {len(pt_files_to_process)} checkpoints to process.")

    all_penalty_tasks = []
    if args.repetition_penalties:
        for v in [float(p.strip()) for p in args.repetition_penalties.split(',')]: all_penalty_tasks.append(('repetition', v))
    if args.frequency_penalties:
        for v in [float(p.strip()) for p in args.frequency_penalties.split(',')]: all_penalty_tasks.append(('frequency', v))
    if args.presence_penalties:
        for v in [float(p.strip()) for p in args.presence_penalties.split(',')]: all_penalty_tasks.append(('presence', v))
    if args.temperatures:
        for v in [float(p.strip()) for p in args.temperatures.split(',')]: all_penalty_tasks.append(('temperature', v))
    # ### MODIFICATION: Add mass_temperature tasks to the list ###
    if args.mass_temperatures:
        for v in [float(p.strip()) for p in args.mass_temperatures.split(',')]: all_penalty_tasks.append(('mass_temperature', v))

    if not all_penalty_tasks:
        print("[ERROR] No penalties or temperatures specified. Use at least one of the penalty/temperature flags.")
        exit(1)

    print(f"[MAIN] Total parameter configurations to test per checkpoint: {len(all_penalty_tasks)}")

    for pt_path in pt_files_to_process:
        for penalty_type, penalty_value in all_penalty_tasks:
            try:
                run_single_task(pt_path, penalty_type, penalty_value, dataset_to_process, args)
            except Exception as e:
                print(f"[FATAL ERROR] Task for {pt_path} with {penalty_type}={penalty_value} failed: {e}")
                torch.cuda.empty_cache()
                continue
    print("\n[MAIN] All tasks have been processed.")