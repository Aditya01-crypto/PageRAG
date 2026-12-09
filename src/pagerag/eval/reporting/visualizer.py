import matplotlib as mpl
import matplotlib.pyplot as plt
from  matplotlib.colors import to_hex
import pandas as pd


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


