from pathlib import Path
from pagerag.eval.generation.experiment_config import ExperimentConfig
import json
eval_unique_key = "er_id"
gen_unique_key ="gr_id"

class MissingExperimentDirectory(ValueError):
    '''Raised when experiment_directory doesn't exist'''

def load_recovery_config(exp_dir:Path|str)->ExperimentConfig:
    exp_dir = Path(exp_dir)
    if not (exp_dir.is_dir()):
        raise MissingExperimentDirectory(f"{exp_dir} doesn't exist")

    for file in exp_dir.iterdir():
        if file.name == "config.json":
            config_file = file

    if not config_file:
        raise ValueError("config.json missing")  

    with open(config_file,"r",encoding="utf-8") as file:
        data = json.load(fp=file) 

    if not data:
        raise ValueError("config.json is empty")

    return ExperimentConfig(**data)

def load_result(result_path:str|Path):
    result=[]
    result_path = Path(result_path)

    if not (result_path.is_file() and result_path.suffix.lower() == ".jsonl"):
        raise ValueError(f"pipeline result path is not a '.jsonl' file , given path : {result_path}")
    with open(result_path,"r",encoding="utf-8") as file:
        for line in file:
            if line.strip():
                result.append(json.loads(line))

    if not result:
        raise ValueError("pipeline result empty")

    return result

def get_previous_generation_result_path(exp_dir:Path|str)->Path:
    '''returns both path for generation pipeline result'''
    exp_dir = Path(exp_dir)
    if not (exp_dir.is_dir()):
        raise MissingExperimentDirectory(f"{exp_dir} doesn't exist")

    gen_file=None
    for file in exp_dir.iterdir():
        if file.name == "generation_result.jsonl":
            gen_file = file

    if not gen_file:
        raise ValueError(f"'generation_result.jsonl' doesn't exist in the given directory {exp_dir}")

    return gen_file

def get_previous_evaluation_result_path(exp_dir:Path|str)->Path:
    exp_dir = Path(exp_dir)
    if not (exp_dir.is_dir()):
        raise MissingExperimentDirectory(f"{exp_dir} doesn't exist")

    eval_file=None
    for file in exp_dir.iterdir():
        if file.name == "score.jsonl":
            eval_file = file

    if not eval_file:
        raise ValueError(f"'score.jsonl' doesn't exist in the given directory {exp_dir}")

    return eval_file

def save_recovery_result(
    result_path: Path,failed_keys: list,recovered_results: list,unique_key: str) -> None:

    if not (result_path.is_file() and result_path.suffix.lower() == ".jsonl"):
        raise ValueError(f"given {result_path} is not an existing .jsonl file")

    if len(failed_keys) != len(recovered_results):
        raise ValueError("Failed keys and recovered_results length should be the same")

    updated_result = []

    with open(result_path, "r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            row = json.loads(line)
            for index, failed_key in enumerate(failed_keys):
                if row.get(unique_key) == failed_key:
                    row = recovered_results[index]
                    break
            updated_result.append(json.dumps(row, ensure_ascii=False) + "\n")

    with open(result_path, "w", encoding="utf-8") as f:
        f.writelines(updated_result)