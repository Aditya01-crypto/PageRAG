import pandas as pd

def filter_successful_score(score_data:pd.DataFrame)->pd.DataFrame:
    status = score_data['evaluation_status'] == "success"
    return score_data[status]

def average_score_groupby_model_and_mode(score_data:pd.DataFrame)->pd.DataFrame:
    metric_average = score_data.groupby(["model","mode"],as_index=False).agg(
        faithfulness =('faithfulness','mean'),
        context_precision = ("context_precision",'mean'),
        context_recall = ("context_recall",'mean'),
        answer_relevancy = ("answer_relevancy",'mean'),
        count = ("faithfulness",'count')
    )
    return metric_average

def average_score_groupby_questiontype_and_mode(score_data:pd.DataFrame)->pd.DataFrame:
    metric_average = score_data.groupby(["question_type","mode"],as_index=False).agg(
        faithfulness =('faithfulness','mean'),
        context_precision = ("context_precision",'mean'),
        context_recall = ("context_recall",'mean'),
        answer_relevancy = ("answer_relevancy",'mean'),
        count = ("faithfulness",'count')        
    )
    return metric_average

