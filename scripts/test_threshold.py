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
import string
from collections import defaultdict

# 假设此脚本存在且工作正常
from scripts.convert_pt_to_hf import convert_pt_to_hf

### 1. 异常事件检测函数 (来自您的提供) ###
def detect_no_punctuation_pattern(text, max_words_without_punct=40):
    punctuation_marks = set(string.punctuation) - {'_'}
    words = text.split()
    if len(words) < max_words_without_punct: return 0
    consecutive_count = 0
    for word in words:
        if any(char in punctuation_marks for char in word):
            consecutive_count = 0
        else:
            consecutive_count += 1
            if consecutive_count >= max_words_without_punct: return -1
    return 0

def detect_repetition(response_str: str) -> float:
    words = [w for seg in response_str.split() for w in seg.split('_')]
    if not words: return 0.0
    token_count = len(words)
    max_repetitions_threshold = max(3, token_count // 50)
    window_size = 10
    if token_count <= window_size: return 0.0
    hash_counts = defaultdict(int)
    for i in range(len(words) - window_size + 1):
        window = tuple(words[i:i + window_size])
        window_hash = hash(window)
        hash_counts[window_hash] += 1
        if hash_counts[window_hash] >= max_repetitions_threshold: return 1.0
    return 0.0

def is_event_triggered(generated_text: str) -> bool:
    """如果任何一个异常被触发，则返回True。"""
    if detect_repetition(generated_text) == 1.0: return True
    if detect_no_punctuation_pattern(generated_text) == -1: return True
    return False

### 2. 自定义 Logits Processor (来自您的提供) ###
class MassTemperatureLogitsProcessor(LogitsProcessor):
    def __init__(self, mass_temperature: float):
        if mass_temperature <= 0: raise ValueError("mass_temperature must be positive.")
        self.mass_temperature = mass_temperature
        self.temp_factor = (1.0 / mass_temperature) - 1.0
    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        if self.mass_temperature == 1.0: return scores
        probs = torch.softmax(scores, dim=-1)
        return scores * (1 + probs * self.temp_factor)

### 3. 核心：批量测试、分析并返回结果 ###
def run_batch_trial_and_analyze(
    llm: LLM,
    tokenizer: AutoTokenizer,
    dataset: List[Dict[str, Any]],
    penalty_type: str,
    penalty_value: float,
    args: argparse.Namespace
) -> (float, List[Dict[str, Any]]):
    """
    对整个数据集运行一次批量生成，返回观测到的异常概率和详细的生成结果。
    """
    vllm_inputs = []
    items_with_images = [item for item in dataset if item.get('images') and len(item['images']) > 0]
    for item in items_with_images:
        messages = [{"role": "user", "content": f"(<image>./</image>)\n{item['problem']}"}]
        final_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        vllm_inputs.append({"prompt": final_prompt, "multi_modal_data": {"image": item['images'][0]}})

    if not vllm_inputs: return 0.0, []

    stop_tokens = ['<|im_end|>', '<|endoftext|>']
    stop_token_ids = tokenizer.convert_tokens_to_ids(stop_tokens)

    sampling_kwargs = {
        'repetition_penalty': 1.0, 'frequency_penalty': 0.0, 'presence_penalty': 0.0,
        'temperature': 0.7, 'top_p': 1.0, 'logits_processors': None,
    }

    if penalty_type == 'mass_temperature':
        sampling_kwargs['logits_processors'] = [MassTemperatureLogitsProcessor(mass_temperature=penalty_value)]
    elif penalty_type == 'temperature':
        sampling_kwargs['temperature'] = penalty_value
    else: # Handles repetition_penalty, frequency_penalty, presence_penalty
        sampling_kwargs[penalty_type] = penalty_value

    sampling_params = SamplingParams(
        stop_token_ids=stop_token_ids, max_tokens=args.max_new_tokens,
        logprobs=1, **sampling_kwargs
    )

    outputs = llm.generate(vllm_inputs, sampling_params, use_tqdm=False)

    event_count = 0
    detailed_results = []
    for original_item, vllm_output in zip(items_with_images, outputs):
        generation_choice = vllm_output.outputs[0]
        generated_text = generation_choice.text
        
        if is_event_triggered(generated_text):
            event_count += 1
        
        ppl = float('inf')
        if generation_choice.logprobs:
            token_logprobs = [list(logprob.values())[0].logprob for logprob in generation_choice.logprobs if logprob]
            if token_logprobs:
                mean_logprob = sum(token_logprobs) / len(token_logprobs)
                ppl = np.exp(-mean_logprob)
        
        detailed_results.append({
            "prompt": original_item['problem'],
            "original_answer": original_item['answer'],
            "generated_text": generated_text,
            "generated_token_ids": generation_choice.token_ids,
            "ppl": float(ppl),
        })
    
    observed_prob = event_count / len(outputs) if outputs else 0.0
    return observed_prob, detailed_results

### 4. 主逻辑：使用二分法寻找阈值并保存所有结果 ###
def find_threshold_with_binary_search(
    pt_path: str,
    penalty_type: str,
    search_range: List[float],
    positive_correlation: bool,
    dataset_items: List[Dict[str, Any]],
    args: argparse.Namespace
):
    pid = os.getpid()
    dirname = os.path.basename(os.path.dirname(pt_path))
    print("-" * 80)
    print(f"[{pid}] Starting Binary Search for Checkpoint: {dirname}, Parameter: {penalty_type}")
    print(f"Search Range: {search_range}, Positive Correlation: {positive_correlation}")

    # --- 模型设置 (严格遵守您的路径拼接规则) ---
    converted_model_path = args.converted_models_root_dir + f"_{dirname}"
    convert_pt_to_hf(pt_file_path=pt_path, hf_template_folder=args.hf_template_dir, output_folder=converted_model_path)

    llm = None
    tokenizer = None
    try:
        tokenizer = AutoTokenizer.from_pretrained(converted_model_path, trust_remote_code=True)
        llm = LLM(
            model=converted_model_path, tensor_parallel_size=4, pipeline_parallel_size=2,
            trust_remote_code=True, max_model_len=args.max_model_len, gpu_memory_utilization=0.90,
            disable_mm_preprocessor_cache=True, limit_mm_per_prompt={"image": 5},
        )
        print(f"[{pid}] Model loaded successfully for binary search.")

        low_bound, high_bound = search_range
        target_prob = 0.05
        history = []
        
        penalty_abbr = {
            'repetition_penalty': 'rep', 'frequency_penalty': 'freq', 'presence_penalty': 'pres',
            'temperature': 'temp', 'mass_temperature': 'mass_temp'
        }
        abbr = penalty_abbr.get(penalty_type, 'unknown')

        for i in range(args.binary_search_iterations):
            mid_value = (low_bound + high_bound) / 2
            if mid_value == low_bound or mid_value == high_bound:
                print(f"  Iteration {i+1}: Precision limit reached. Stopping search.")
                break

            print(f"\n  Iteration {i+1}/{args.binary_search_iterations}: Testing {penalty_type} = {mid_value:.4f}")
            
            observed_prob, trial_results = run_batch_trial_and_analyze(llm, tokenizer, dataset_items, penalty_type, mid_value, args)
            
            # --- 新增：保存当前轮次的生成结果 ---
            output_filename = f"_{dirname}_{abbr}{mid_value:.4f}.json"
            # 严格遵守您的路径拼接规则
            output_json_path = args.output_root_dir + output_filename
            os.makedirs(os.path.dirname(args.output_root_dir), exist_ok=True)
            with open(output_json_path, 'w', encoding='utf-8') as f:
                json.dump(trial_results, f, indent=4, ensure_ascii=False)
            print(f"  -> Saved {len(trial_results)} generation results to {output_json_path}")
            # --- 结束 ---

            print(f"  -> Observed Event Probability: {observed_prob:.2%}")
            history.append({'value': mid_value, 'prob': observed_prob})

            if positive_correlation:
                if observed_prob < target_prob: low_bound = mid_value
                else: high_bound = mid_value
            else:
                if observed_prob < target_prob: high_bound = mid_value
                else: low_bound = mid_value
            print(f"  -> New Search Range: [{low_bound:.4f}, {high_bound:.4f}]")

        estimated_threshold = (low_bound + high_bound) / 2
        print("\n--- Binary Search Complete ---")
        print(f"Final Search Range: [{low_bound:.4f}, {high_bound:.4f}]")
        print(f"Estimated Threshold for ~5% Event Rate: {estimated_threshold:.4f}")

        result_data = {
            'checkpoint_dir': dirname, 'penalty_type': penalty_type,
            'estimated_threshold': estimated_threshold, 'final_range': [low_bound, high_bound],
            'target_probability': target_prob, 'iterations': len(history),
            'positive_correlation': positive_correlation, 'search_history': history
        }
        summary_filename = f"binary_search_summary_{dirname}_{penalty_type}.json"
        summary_json_path = args.output_root_dir+summary_filename
        with open(summary_json_path, 'w') as f:
            json.dump(result_data, f, indent=4)
        print(f"Binary search summary saved to {summary_json_path}")

    finally:
        if llm is not None: del llm
        if tokenizer is not None: del tokenizer
        torch.cuda.empty_cache()
        print(f"[{pid}] Model and memory released.")
        print("-" * 80)

### 5. 主执行入口 ###
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run binary search to find penalty thresholds with vLLM.")
    parser.add_argument('--pt_root_dir', type=str, default='/cephfs/shared/huggingface/minicpmv45-ckpt/pretrain/')
    # parser.add_argument('--pt_root_dir', type=str, default='/cephfs/shared/huggingface/minicpmv45-ckpt/bad')
    parser.add_argument('--hf_template_dir', type=str, default='/cephfs/shared/huggingface/MiniCPM-V-4_5')
    parser.add_argument('--converted_models_root_dir', type=str, default='/cephfs/shared/tmp_model/pt')
    parser.add_argument('--dataset_path', type=str, default='/cephfs/shared/huggingface/rep_500')
    parser.add_argument('--output_root_dir', type=str, default='/cephfs/shared/infer_outputs/minicpmv45_infer_pt') # 推荐末尾加斜杠
    parser.add_argument('--max_new_tokens', type=int, default=2048)
    parser.add_argument('--max_model_len', type=int, default=4096)

    parser.add_argument('--binary_search_penalty_types', type=str, default='repetition',
                        help="逗号分隔的惩罚类型, e.g., 'repetition,frequency,presence,temperature,mass_temperature'")
    parser.add_argument('--binary_search_ranges', type=str, default='1.0-1.1',
                        help="逗号分隔的搜索范围, e.g., '1.0-1.5,0.0-1.0,0.0-1.0,0.5-2.0,1.0-3.0'")
    parser.add_argument('--binary_search_correlations', type=str, default='true',
                        help="逗号分隔的相关性(true/false), e.g., 'false,false,false,true,true'")
    parser.add_argument('--binary_search_iterations', type=int, default=10, help="二分法迭代次数")

    args = parser.parse_args()

    print(f"[MAIN] Loading dataset from {args.dataset_path}...")
    full_dataset = datasets.load_from_disk(args.dataset_path)
    dataset_to_process = list(full_dataset)
    print(f"[MAIN] Dataset prepared. Total samples per batch trial: {len(dataset_to_process)}")

    pt_files_to_process = [p for d in os.listdir(args.pt_root_dir) if os.path.isdir(os.path.join(args.pt_root_dir, d)) for p in glob.glob(os.path.join(args.pt_root_dir, d, '*.pt'))]
    print(f"[MAIN] Found {len(pt_files_to_process)} checkpoints to process.")

    # --- 解析二分法任务 ---
    penalty_map = {
        'repetition': 'repetition_penalty', 'frequency': 'frequency_penalty', 'presence': 'presence_penalty',
        'temperature': 'temperature', 'mass_temperature': 'mass_temperature'
    }
    user_penalty_types = [p.strip() for p in args.binary_search_penalty_types.split(',')]
    penalty_types = [penalty_map.get(p, p) for p in user_penalty_types] # 转换为vLLM参数名
    
    ranges_str = [r.strip() for r in args.binary_search_ranges.split(',')]
    correlations_str = [c.strip().lower() for c in args.binary_search_correlations.split(',')]

    if not (len(penalty_types) == len(ranges_str) == len(correlations_str)):
        print("[ERROR] --binary_search_... 参数的数量必须一致!")
        exit(1)

    search_tasks = []
    for i, p_type in enumerate(penalty_types):
        try:
            low, high = map(float, ranges_str[i].split('-'))
            is_positive = correlations_str[i] == 'true'
            search_tasks.append({'type': p_type, 'range': [low, high], 'corr': is_positive})
        except Exception as e:
            print(f"[ERROR] 解析任务参数时出错: {e}. 请检查格式。")
            exit(1)

    print(f"[MAIN] Total binary search configurations to run per checkpoint: {len(search_tasks)}")

    for pt_path in pt_files_to_process:
        for task in search_tasks:
            try:
                find_threshold_with_binary_search(
                    pt_path=pt_path, penalty_type=task['type'], search_range=task['range'],
                    positive_correlation=task['corr'], dataset_items=dataset_to_process, args=args
                )
            except Exception as e:
                print(f"[FATAL ERROR] Binary search task for {pt_path} with {task['type']} failed: {e}")
                torch.cuda.empty_cache()
                continue
    
    print("\n[MAIN] All binary search tasks have been processed.")