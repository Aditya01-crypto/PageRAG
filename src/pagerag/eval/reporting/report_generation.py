import matplotlib.pyplot as plt
from pagerag.eval.reporting.data_loader import load_config_and_score
from pagerag.eval.reporting.analysis import filter_successful_score,average_score_groupby_questiontype_and_mode,average_score_groupby_model_and_mode
from pagerag.eval.reporting.visualizer import plot_question_type_comparison,plot_model_comparison,generate_color_map,plot_table,plot_experiment_comparison_table
from pathlib import Path
import pandas as pd
import json
from pagerag.eval.reporting.compare import get_experiment_comparison_data,get_experiment_config_diff

def create_report_directory(exp_dir:Path)->Path:
    if not exp_dir.is_dir():
        raise ValueError("given directory doesn't exist")
    report_path = exp_dir/'reports'
    report_path.mkdir(exist_ok=True)
    return report_path



def generate_summary(modelmode:pd.DataFrame,questypmode:pd.DataFrame,destination_dir:Path)->Path:
    
    model_mode_data = modelmode.to_dict(orient="records")
    questypmode_data = questypmode.to_dict(orient="records")
    if not ( model_mode_data or questypmode_data):
        raise ValueError("No results to summarize")

    combinded_data = {
        "average_metric":[
            {"group_by_model_mode":model_mode_data,
             "group_by_questiontype_mode":questypmode_data}
        ]
    }
    destination = destination_dir/'summary.json'

    with open(destination,"w",encoding='utf-8')as file:
        json.dump(combinded_data,file,indent=4,ensure_ascii=False)

    return destination

def generate_report(exp_dir:Path|str,show:bool=False)->None:
    exp_dir = Path(exp_dir)
    config , score = load_config_and_score(exp_dir)
    score = filter_successful_score(score)

    if  score.empty:
        raise ValueError("No successful scores to generate report")
        
    bymodelmode = average_score_groupby_model_and_mode(score)
    byquestiontypemode = average_score_groupby_questiontype_and_mode(score)

    models = config.models
    models_color_map = generate_color_map(models)

    question_type = score["question_type"].unique().tolist()
    questiontype_cmap = generate_color_map(question_type,cmap_name="tab20")

    model_mode_fig =plot_model_comparison(bymodelmode,models_color_map)
    questiontype_mode_fig=plot_question_type_comparison(byquestiontypemode,questiontype_cmap)
    model_mode_table = plot_table(bymodelmode)
    questiontype_mode_table = plot_table(byquestiontypemode)
    

    destination_dir : Path = create_report_directory(exp_dir)

    model_mode_fig.savefig(destination_dir/"average_score_groupby_model_mode.png",dpi=300,bbox_inches='tight')
    questiontype_mode_fig.savefig(destination_dir/"average_score_groupby_question_type_mode.png",dpi=300,bbox_inches='tight')
    model_mode_table.save_svg(destination_dir/"average_score_groupby_model_mode_table.svg",title="Average Metric groupby Model Mode")
    questiontype_mode_table.save_svg(destination_dir/"average_score_groupby_question_type_mode_table.svg",title="Average Metric groupby Questiontype Mode")

    if show:
        plt.show()
    plt.close(model_mode_fig)
    plt.close(questiontype_mode_fig)

    report_summary_path = generate_summary(bymodelmode,byquestiontypemode,destination_dir=destination_dir)

    print(f"report summary saved at {report_summary_path} ")


def compare_experiment(exp_dir1:Path|str,exp_dir2:Path|str,lower_is_better:list=["latency","error_rate"]):
    exp_dir1,exp_dir2 = Path(exp_dir1),Path(exp_dir2)
    
    if not (exp_dir1.is_dir() and exp_dir1.is_dir()):
        raise ValueError(f"Given experiment directory for comparison doesn't exist\n,given \nbase_directory:{exp_dir1}\ncandidate_directory:{exp_dir2}")

    config1,score1 = load_config_and_score(exp_dir=exp_dir1)
    config2,score2 = load_config_and_score(exp_dir=exp_dir2)

    exp1_score_column = set(score1.columns)
    exp2_score_column = set(score2.columns)

    if not(exp1_score_column == exp2_score_column):
        raise ValueError("Given experiment directory data to compare doesn't have matching columns")

    config_diff = get_experiment_config_diff(config1,config2)
    if not config_diff :
        raise ValueError("No configuration difference between experiments. Thus no pointing in comparining evalution result for given experiment directories")

    base_score = filter_successful_score(score1)
    candidate_score = filter_successful_score(score2)

    candidate_bymodelmode =  average_score_groupby_model_and_mode(candidate_score)
    base_bymodelmode = average_score_groupby_model_and_mode(base_score)

    candidate_byquestiontype_mode= average_score_groupby_questiontype_and_mode(candidate_score)
    base_byquestiontype_mode = average_score_groupby_questiontype_and_mode(base_score)


    comparison_data_model=get_experiment_comparison_data(base_bymodelmode,candidate_bymodelmode,keys=['model','mode'],lower_better=lower_is_better)

    comparison_data_questiontype = get_experiment_comparison_data(base_byquestiontype_mode,candidate_byquestiontype_mode,keys=['question_type','mode'],lower_better=lower_is_better)

    comparison_dir = exp_dir2/"comparison_result"
    comparison_dir.mkdir(exist_ok=True)

    save_name = f"{exp_dir1.name}Vs{exp_dir2.name}"
    console = plot_experiment_comparison_table(comparison_data_model,config_diff=config_diff)
    console.save_svg(comparison_dir/f"{save_name}_mm.svg",title="Base Experiment vs Candidate Experiment by Model_mode")
    console = plot_experiment_comparison_table(comparison_data_questiontype,config_diff=config_diff)
    console.save_svg(comparison_dir/f"{save_name}_qtm.svg",title="Base Experiment vs Candidate Experiment by QuestionType_mode")

if __name__ == "__main__":
    compare_experiment(exp_dir1='src/pagerag/eval/result/experiment_1',exp_dir2='src/pagerag/eval/result/experiment_2',)
    