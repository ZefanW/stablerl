# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from collections import defaultdict

import torch

from verl import DataProto
from verl.utils.reward_score import default_compute_score
from verl.workers.reward_manager import register
from verl.workers.reward_manager.abstract import AbstractRewardManager
import string

@register("dapo")
class DAPORewardManager(AbstractRewardManager):
    """The reward manager."""

    def __init__(
        self,
        tokenizer,
        num_examine,
        compute_score=None,
        reward_fn_key="data_source",
        max_resp_len=None,
        overlong_buffer_cfg=None,
    ) -> None:
        self.tokenizer = tokenizer
        self.num_examine = num_examine  # the number of batches of decoded responses to print to the console
        self.compute_score = compute_score or default_compute_score
        self.reward_fn_key = reward_fn_key
        self.overlong_buffer_cfg = overlong_buffer_cfg
        self.max_resp_len = max_resp_len

        if self.overlong_buffer_cfg is not None:
            assert self.max_resp_len is not None, (
                f"max_resp_len must be provided if {overlong_buffer_cfg=}, but got None"
            )
            assert self.max_resp_len >= self.overlong_buffer_cfg.len, (
                "max_resp_len must be larger than overlong_buffer.len"
            )


    def __call__(self, data: DataProto, return_dict: bool = False):
        """We will expand this function gradually based on the available datasets"""

        if "rm_scores" in data.batch.keys():
            if return_dict:
                reward_extra_keys = data.meta_info.get("reward_extra_keys", [])
                reward_extra_info = {key: data.non_tensor_batch[key] for key in reward_extra_keys}
                return {"reward_tensor": data.batch["rm_scores"], "reward_extra_info": reward_extra_info}
            else:
                return data.batch["rm_scores"]

        reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
        reward_extra_info = defaultdict(list)

        already_print_data_sources = {}

        for i in range(len(data)):
            data_item = data[i]

            prompt_ids = data_item.batch["prompts"]
            prompt_length = prompt_ids.shape[-1]
            valid_prompt_length = data_item.batch["attention_mask"][:prompt_length].sum()
            valid_prompt_ids = prompt_ids[-valid_prompt_length:]

            response_ids = data_item.batch["responses"]
            valid_response_length = data_item.batch["attention_mask"][prompt_length:].sum()
            valid_response_ids = response_ids[:valid_response_length]

            # decode
            prompt_str = self.tokenizer.decode(valid_prompt_ids, skip_special_tokens=True)
            # NOTE: Use skip_special_tokens=False to correctly detect the presence of EOS
            full_response_str = self.tokenizer.decode(valid_response_ids, skip_special_tokens=False)
            response_str = self.tokenizer.decode(valid_response_ids, skip_special_tokens=True)
            
            eos_token = self.tokenizer.eos_token
            
            # --- START of new checks ---

            # 1. Clipped response check (no EOS token at the end)
            # A response is considered clipped if it's not empty and doesn't end with the EOS token.
            is_clipped = 0.0
            if valid_response_length > 0 and not full_response_str.endswith(eos_token):
                is_clipped = 1.0
            reward_extra_info["is_clipped"].append(is_clipped)

            # 2. Repetitive behavior check
            is_repetitive = self._check_repetition(response_str)
            reward_extra_info["is_repetitive"].append(is_repetitive)

            # 3. No punctuation check
            has_no_punctuation = self._detect_no_punctuation(response_str)
            reward_extra_info["has_no_punctuation"].append(has_no_punctuation)

            # 4. format check
            from math_verify.metric import math_metric
            from math_verify.parser import ExprExtractionConfig, LatexExtractionConfig, parse 
            is_bad_format = 0. if len(parse(response_str, [LatexExtractionConfig(), ExprExtractionConfig()]))>0 else 1.
            reward_extra_info['is_bad_format'].append(is_bad_format)

            # --- END of new checks ---

            if response_str.endswith(eos_token):
                response_str = response_str[: -len(eos_token)]

            ground_truth = data_item.non_tensor_batch["reward_model"]["ground_truth"]
            data_source = data_item.non_tensor_batch[self.reward_fn_key]
            extra_info = data_item.non_tensor_batch.get("extra_info", None)

            result = self.compute_score(
                data_source=data_source,
                solution_str=response_str,
                ground_truth=ground_truth,
                extra_info=extra_info,
            )

            score: float
            if isinstance(result, dict):
                score = result["score"]
                for key, value in result.items():
                    reward_extra_info[key].append(value)
            else:
                score = result
                reward_extra_info["acc"].append(score)

            reward = score

            if self.overlong_buffer_cfg and self.overlong_buffer_cfg.enable:
                overlong_buffer_len = self.overlong_buffer_cfg.len
                expected_len = self.max_resp_len - overlong_buffer_len
                exceed_len = valid_response_length - expected_len
                overlong_penalty_factor = self.overlong_buffer_cfg.penalty_factor
                overlong_reward = min(-exceed_len / overlong_buffer_len * overlong_penalty_factor, 0)
                reward += overlong_reward
                if self.overlong_buffer_cfg.log:
                    reward_extra_info["overlong_reward"].append(overlong_reward)
                    reward_extra_info["overlong"].append(float(overlong_reward < 0))

            reward_tensor[i, valid_response_length - 1] = reward

            if data_source not in already_print_data_sources:
                already_print_data_sources[data_source] = 0

            if already_print_data_sources[data_source] < self.num_examine:
                already_print_data_sources[data_source] += 1
                print("[prompt]", prompt_str)
                print("[response]", response_str)
                print("[ground_truth]", ground_truth)
                if isinstance(result, dict):
                    for key, value in result.items():
                        print(f"[{key}]", value)
                else:
                    print("[score]", score)

        if return_dict:
            return {
                "reward_tensor": reward_tensor,
                "reward_extra_info": reward_extra_info,
            }
        else:
            return reward_tensor
    
    # ADDED: Repetition check method
    def _check_repetition(self, response_str: str) -> float:
        """
        Checks for excessive n-gram repetitions.
        Returns 1.0 if abnormal repetition is found, 0.0 otherwise.
        """
        words = []
        for segment in response_str.split():
            words.extend(segment.split('_'))

        if not words:
            return 0.0

        token_count = len(words)
        max_repetitions_threshold = max(3, token_count // 50)
        window_size = 10

        if token_count <= window_size:
            return 0.0

        hash_counts = defaultdict(int)
        
        for i in range(len(words) - window_size + 1):
            window = tuple(words[i:i + window_size])
            window_hash = hash(window)
            hash_counts[window_hash] += 1
            if hash_counts[window_hash] >= max_repetitions_threshold:
                return 1.0 # Abnormal behavior found

        return 0.0 # Normal

    # ADDED: Punctuation check method
    def _detect_no_punctuation(self, text: str, max_words_without_punct: int = 40) -> float:
        """
        Check if there are 40 consecutive words without punctuation.
        Returns 1.0 if the pattern is found (abnormal), 0.0 otherwise.
        """
        punctuation_marks = set(string.punctuation) - {'_'}
        words = text.split()

        if len(words) < max_words_without_punct:
            return 0.0

        consecutive_count = 0
        for word in words:
            if any(char in punctuation_marks for char in word):
                consecutive_count = 0
            else:
                consecutive_count += 1
                if consecutive_count >= max_words_without_punct:
                    return 1.0 # Abnormal behavior found
        return 0.0 # Normal