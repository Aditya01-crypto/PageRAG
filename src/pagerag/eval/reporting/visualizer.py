import matplotlib as mpl
import matplotlib.pyplot as plt
from  matplotlib.colors import to_hex
import pandas as pd
from rich.table import Table
from rich.console import Console

MODEL_KEY='model'
QUESTIONTYPE_KEY = 'question_type'
def generate_color_map(attribute:list[str],custom_colors:list|None = None,cmap_name:str="tab10"):
    if custom_colors:
        if len(custom_colors)<len(attribute):
            raise ValueError("custom_colors should have length equal to attribute parameter ")
        n = len(custom_colors)
        return {model: custom_colors[i % n]
                for i,model in enumerate(attribute)
                }
    if len(attribute)>10 and cmap_name == "tab10":
        cmap_name ="tab20"

    cmap = mpl.colormaps[cmap_name]

    return {
        model: to_hex((cmap(i % cmap.N)))
        for i,model in enumerate(attribute)
    }

def plot_table(data:pd.DataFrame)->Console:
    table = Table(title="Average Metric Table")
    for col in data.columns:
        table.add_column(col,style='cyan')

    for row in data.itertuples(index= False):
        table.add_row(*[str(val) for val in row])

    console = Console(record=True)
    console.print(table)
    return  console

def plot_experiment_comparison_table(comparison_frame:pd.DataFrame,config_diff:list)->Console:
    
    if not config_diff :
        print(f"No config difference found... still producing comparison results")

    table = Table(title="Base Experiment vs Candidate Experiment")
    visible_columns=[]

    if MODEL_KEY in set(comparison_frame.columns):
        visible_columns.append(MODEL_KEY)
        firstcol = MODEL_KEY
    elif QUESTIONTYPE_KEY in set(comparison_frame.columns):
        visible_columns.append(QUESTIONTYPE_KEY)
        firstcol = QUESTIONTYPE_KEY 

    visible_columns.extend(['mode','metric','base_score','cand_score','diff'])

    console = Console(record=True,force_terminal=True,color_system="truecolor")

    for col in  visible_columns:
        justify= "right" if col in ['base_score','cand_score','diff'] else 'left' 
        table.add_column(col,justify=justify)
    for row in comparison_frame.itertuples():
        diff_str = f"{row.diff:+.4f}"
        if row.is_better:
            colored_diff = f"[#2ecc71]{diff_str}[/#2ecc71]"
        elif row.diff == 0:
            colored_diff = f"[dim]{diff_str}[/dim]"
        else:
            colored_diff = f"[red]{diff_str}[/red]"
        if firstcol == QUESTIONTYPE_KEY:
            table.add_row(
                str(row.question_type),
                str(row.mode),
                str(row.metric),
                f"{row.base_score:.4f}",
                f"{row.cand_score:.4f}",
                colored_diff
            )
        else:
            table.add_row(
                str(row.model),
                str(row.mode),
                str(row.metric),
                f"{row.base_score:.4f}",
                f"{row.cand_score:.4f}",
                colored_diff 
            )
            
    console.print(f"[cyan]Candidate Experiment's Config Difference Compared to Base Experiment's Config\n{config_diff}[/cyan]")
    console.print(table)
    return console
        


def plot_model_comparison(model_mode_score:pd.DataFrame,color_map:dict):
    df = model_mode_score
    bar_colors = df["model"].map(color_map).to_list()
    df["group_label"] =  df["model"]+'\n'+df['mode']


    fig, axes = plt.subplots(ncols=2,nrows=2,figsize=(14,10))

    axes[0,0].barh(df['group_label'],df['faithfulness'],color=bar_colors)
    axes[0,0].set_title('Average Faithfulness')
    axes[0,0].set_xlabel('Faithfulness')

    axes[0,1].barh(df['group_label'],df['answer_relevancy'],color=bar_colors)
    axes[0,1].set_title('Average Answer Relevancy')
    axes[0,1].set_xlabel('Answer Relevancy')

    axes[1,0].barh(df['group_label'],df['context_precision'],color=bar_colors)
    axes[1,0].set_title('Average Context Precision')
    axes[1,0].set_xlabel('Context Precision')

    axes[1,1].barh(df['group_label'],df['context_recall'],color=bar_colors)
    axes[1,1].set_title('Average Context Recall')
    axes[1,1].set_xlabel('Context Recall')

    plt.suptitle('Average Metrics by Model and Mode ')
    plt.tight_layout()
    return fig

def plot_question_type_comparison(question_mode_score:pd.DataFrame,color_map:dict):
    df = question_mode_score
    bar_colors = df["question_type"].map(color_map).to_list()
    df["group_label"] =  df["question_type"]+'\n'+df['mode']


    fig, axes = plt.subplots(ncols=2,nrows=2,figsize=(14,10))

    axes[0,0].barh(df['group_label'],df['faithfulness'],color=bar_colors)
    axes[0,0].set_title('Average Faithfulness')
    axes[0,0].set_xlabel('Faithfulness')

    axes[0,1].barh(df['group_label'],df['answer_relevancy'],color=bar_colors)
    axes[0,1].set_title('Average Answer Relevancy')
    axes[0,1].set_xlabel('Answer Relevancy')

    axes[1,0].barh(df['group_label'],df['context_precision'],color=bar_colors)
    axes[1,0].set_title('Average Context Precision')
    axes[1,0].set_xlabel('Context Precision')

    axes[1,1].barh(df['group_label'],df['context_recall'],color=bar_colors)
    axes[1,1].set_title('Average Context Recall')
    axes[1,1].set_xlabel('Context Recall')

    plt.suptitle('Average Metrics by Model and Mode ')
    plt.tight_layout()
    return fig


