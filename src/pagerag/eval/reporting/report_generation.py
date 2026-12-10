import matplotlib.pyplot as plt
from pagerag.eval.reporting.data_loader import load_config_and_score
from pagerag.eval.reporting.analysis import filter_successful_score,average_score_groupby_questiontype_and_mode,average_score_groupby_model_and_mode
from pagerag.eval.reporting.visualizer import plot_question_type_comparison,plot_model_comparison,generate_color_map
from pathlib import Path
import pandas as pd
import json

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

    destination_dir : Path = create_report_directory(exp_dir)

    model_mode_fig.savefig(destination_dir/"average_score_groupby_model_mode.png",dpi=300,bbox_inches='tight')
    questiontype_mode_fig.savefig(destination_dir/"average_score_groupby_question_type_mode.png",dpi=300,bbox_inches='tight')

    if show:
        plt.show()
    plt.close(model_mode_fig)
    plt.close(questiontype_mode_fig)
    report_summary_path = generate_summary(bymodelmode,byquestiontypemode,destination_dir=destination_dir)

    print(f"report summary saved at {report_summary_path} ")