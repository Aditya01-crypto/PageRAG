from pathlib import Path
from pagerag.eval.generation.experiment_config import ExperimentConfig
import json
def load_recovery_config(exp_dir:Path|str)->ExperimentConfig:
    exp_dir = Path(exp_dir)
    if not (exp_dir.is_dir()):
        raise ValueError(f"{exp_dir} doesn't exist")

    for file in exp_dir.iterdir():
        if file.name == "config.json":
            config_file = file

    if not config_file:
        raise ValueError("config.json missing")  

    with open(config_file,"r",encoding="utf-8") as file:
        data = json.load(fp=file) 

    if not data:
        raise ValueError("config.json is empty")
    print(data)
    return ExperimentConfig(**data)

def get_previous_generation_result_path(exp_dir:Path|str)->Path:
    '''returns both path for generation pipeline result and experiment configuration'''
    exp_dir = Path(exp_dir)
    if not (exp_dir.is_dir()):
        raise ValueError(f"{exp_dir} doesn't exist")

    gen_file=None
    for file in exp_dir.iterdir():
        if file.name == "generation_result.jsonl":
            gen_file = file

    if not gen_file:
        raise ValueError(f"'generation_result.jsonl' doesn't exist in the given directory {exp_dir}")

    return gen_file