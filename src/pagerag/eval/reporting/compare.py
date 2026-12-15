
import pandas as pd
from pagerag.eval.generation.experiment_config import ExperimentConfig

def show_different(data1:dict,data2:dict):
    diff=[]
    for key,value in data1.items():
        if data2[key]!=value:
            diff.append({key:data2[key]})
    return diff

def get_experiment_config_diff(config1:ExperimentConfig,config2:ExperimentConfig):

    base_config = config1 
    base_gen = base_config.generation_config.model_dump()
    base_eval = base_config.eval_config.model_dump()
    base_config= base_config.model_dump(exclude={'generation_config','eval_config'})

    candidate_config = config2
    candidate_gen = candidate_config.generation_config.model_dump()
    candidate_eval = candidate_config.eval_config.model_dump()
    candidate_config= candidate_config.model_dump(exclude={'generation_config','eval_config'})

    if not (set(base_config.keys())==set(candidate_config.keys())):
        raise ValueError("given experiments to compare doesn't have same config fields")
    if not (set(base_gen.keys())==set(candidate_gen.keys())):
        raise ValueError("given experiments to compare doesn't have same generation config fields")
    if not (set(base_eval.keys())==set(candidate_eval.keys())):
        raise ValueError("given experiments to compare doesn't have same evaluation config fields")
    
    
    config_diff = show_different(base_config,candidate_config)
    gen_diff = show_different(base_gen,candidate_gen)
    eval_diff = show_different(base_eval,candidate_eval)


    config_difference = config_diff+gen_diff+eval_diff

    return config_difference

def get_experiment_comparison_data(data1:pd.DataFrame,data2:pd.DataFrame,keys:list[str],lower_better:list=["latency"]):
    #assumes given dataframes has the same columns 
    metrics =['faithfulness','context_precision','context_recall','answer_relevancy']
    if isinstance(keys,list)==False or not keys:
        raise ValueError("keys parameter not specified or provided with right value")
    
    columns =set(data1.columns)
    if not (set(keys)<= columns):
        raise ValueError("Given composite key column not found in experiment score")

    data1 = pd.melt(
        id_vars=keys,
        value_vars=metrics,
        var_name='metric',
        value_name='score'
        ,frame=data1
    )
    data2 = pd.melt(        
        id_vars=keys,
        value_vars=metrics,
        var_name='metric',
        value_name='score'
        ,frame=data2
    )

    keys.append('metric')# inorder to do inner join on metrics column as well

    matches = pd.merge(data1,data2,on=keys,how='inner',suffixes=('_base','_cand'))

    matches = matches.rename(columns={"score_base":'base_score',"score_cand":"cand_score"})
    matches['diff'] = matches['cand_score']- matches['base_score']
    matches['is_better'] = matches['diff']>0 

    mask = matches['metric'].isin(lower_better)

    matches.loc[mask,'is_better'] = ~matches.loc[mask,'is_better']#flip value for column is_better for metrics that is considered as improvement  when they are less than base experiment score

    return matches