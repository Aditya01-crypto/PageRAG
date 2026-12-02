'''Saves llmresposne + question data + experiment metadata'''
from pathlib import Path

from pagerag.eval.generation.experiment_config import ExperimentConfig

def save_experiment_config(destination:Path,exp_config:ExperimentConfig):
    filename = "config.json"
    file_destination = destination/filename
    file_destination.write_text(exp_config.model_dump_json(indent=2),encoding="utf-8")