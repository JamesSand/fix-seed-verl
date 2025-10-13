import os
import argparse
import datasets

from datasets import load_dataset

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local_dir', default='./data/deepmath')
    args = parser.parse_args()
    instruction_following = "Let's think step by step and output the final answer within \\boxed{}."
    # train data
    train_data = load_dataset("zwhe99/DeepMath-103K", split='train')
    def process_fn_train(example, idx):
        question = example['question'] + " " + instruction_following
        data = {
            "data_source": "deepmath-103k",
            "prompt": [
                {
                    "role": "system",
                    "content": r"Please reason step by step, and put your final answer within \boxed{}."
                },
                {
                    "role": "user",
                    "content": question
                },                
            ],
            "ability": "math",
            "reward_model": {
                "style": "rule",
                "ground_truth": example["final_answer"]
            },
            "extra_info": {
                'split': 'train',
                'index': idx,
                'answer': example["final_answer"],
                "question": example["question"],
            },
            # "r1": example["r1_solution_1"]
        }
        return data
    
    KEEP = ["data_source", "prompt", "ability", "reward_model", "extra_info"]
    train_dataset = train_data.map(function=process_fn_train, with_indices=True)
    
    train_dataset = train_dataset.select_columns(KEEP)
    train_dataset.to_parquet(os.path.join(args.local_dir, 'train.parquet'))
    print(f"Train: {len(train_dataset)}")