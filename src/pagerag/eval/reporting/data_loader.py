from pagerag.eval.recovery_utils import load_recovery_config,get_previous_evaluation_result_path
from pathlib import Path
import pandas as pd
from pagerag.eval.generation.experiment_config import ExperimentConfig

def load_score_and_config(exp_dir:Path|str)->tuple[ExperimentConfig,pd.DataFrame]:
    '''returns a collection of config_data and score data in form of  tuple[dict,DataFrame] '''
    config_data = load_recovery_config(exp_dir)
    score_path = get_previous_evaluation_result_path(exp_dir)
    score_df = pd.read_json(score_path,lines=True)
    print(score_df.head(5))
    print(score_df.describe())
    print(score_df.columns)
    return config_data,score_df



