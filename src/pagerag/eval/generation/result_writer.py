'''Saves llmresposne + question data + experiment metadata'''
from pathlib import Path

from pagerag.eval.generation.experiment_config import ExperimentConfig
import json
import asyncio

_WRITE_LOCKS : dict[Path,asyncio.Lock] ={}

def _get_lock(filepath:Path):
    resolved = filepath.resolve()
    lock = _WRITE_LOCKS.get(resolved)
    if lock is None:
        lock = asyncio.Lock()
        _WRITE_LOCKS[filepath] = lock
    return lock

def _append_line(filepath:Path,line:str) -> None:
    with open(filepath,"a",encoding="utf-8") as file:
        file.write(line)


def save_experiment_config(destination:Path,exp_config:ExperimentConfig):
    filename = "config.json"
    file_destination = destination/filename
    file_destination.write_text(exp_config.model_dump_json(indent=2),encoding="utf-8")


async def save_result(result:dict,save_dir:Path):
    save_dir = Path(save_dir)
    if not save_dir.is_dir():
        raise ValueError(f"Save Directory doesn't exist , path = {save_dir}")
    filepath = save_dir/"generation_result.jsonl"
    line = json.dumps(result,ensure_ascii=False)+"\n"
    lock = _get_lock(filepath)
    async with lock:
        await asyncio.to_thread(_append_line,filepath,line)

    return filepath
