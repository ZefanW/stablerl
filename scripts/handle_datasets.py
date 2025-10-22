# 对数据集做基本处理
import datasets
INSTRUCTION= '\nPlease think step by step, and present the answer in LaTex format: \\boxed{Your Answer}'

def handle_deepscaler(input='agentica-org/DeepScaleR-Preview-Dataset',output='/cephfs/shared/wzf/data/deepscaler.parquet'):
    dataset = datasets.load_dataset(input, split='train')
    output_dataset = []
    for i,entry in enumerate(dataset):
        output_dataset.append({
            "data_source": 'deepscaler',
            "prompt": [{
                "role": "user",
                "content": entry['problem']+INSTRUCTION,
            }],
            "ability": "math",
            "reward_model": {
                "style": "rule",
                "ground_truth": entry['answer']
            },
            "extra_info": {
                'split': 'train',
                'index': i
            }
        })
    output_dataset = datasets.Dataset.from_list(output_dataset)
    print(output_dataset[0])
    output_dataset.to_parquet(output)

def handle_aime24(input='hendrydong/aime24',output='/cephfs/shared/wzf/data/aime24.parquet'):
    dataset = datasets.load_dataset(input, split='test')
    output_dataset = []
    for i,entry in enumerate(dataset):
        output_dataset.append({
            "data_source": 'aime24',
            "prompt": [{
                "role": "user",
                "content": entry['problem']+INSTRUCTION,
            }],
            "ability": "math",
            "reward_model": {
                "style": "rule",
                "ground_truth": entry['solution'][7:-1]
            },
            "extra_info": {
                'split': 'train',
                'index': i
            }
        })
    output_dataset = datasets.Dataset.from_list(output_dataset)
    print(output_dataset[0])
    output_dataset.to_parquet(output)


def handle_aime25(input='math-ai/aime25',output='/cephfs/shared/wzf/data/aime25.parquet'):
    dataset = datasets.load_dataset(input, split='test')
    output_dataset = []
    for i,entry in enumerate(dataset):
        output_dataset.append({
            "data_source": 'aime25',
            "prompt": [{
                "role": "user",
                "content": entry['problem']+INSTRUCTION,
            }],
            "ability": "math",
            "reward_model": {
                "style": "rule",
                "ground_truth": entry['answer']
            },
            "extra_info": {
                'split': 'train',
                'index': i
            }
        })
    output_dataset = datasets.Dataset.from_list(output_dataset)
    print(output_dataset[0])
    output_dataset.to_parquet(output)


def handle_amc23(input='math-ai/amc23', output='/cephfs/shared/wzf/data/amc23.parquet'):
    dataset = datasets.load_dataset(input, split='test')
    output_dataset = []
    for i, entry in enumerate(dataset):
        output_dataset.append({
            "data_source": 'amc23',
            "prompt": [{
                "role": "user",
                "content": entry['question'] + INSTRUCTION,
            }],
            "ability": "math",
            "reward_model": {
                "style": "rule",
                "ground_truth": entry['answer']
            },
            "extra_info": {
                'split': 'train',
                'index': i
            }
        })
    output_dataset = datasets.Dataset.from_list(output_dataset)
    print(output_dataset[0])
    output_dataset.to_parquet(output)


if __name__ == '__main__':
    # handle_deepscaler()
    # handle_aime24()
    handle_aime25()
    handle_amc23()
