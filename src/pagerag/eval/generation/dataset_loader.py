'''Load the dataset for runner.py'''
from pathlib import Path
import json

def load_question(question_path:Path|str):
    q_path =Path(question_path)

    if not q_path.exists():
        raise FileNotFoundError(f"Question File doesn't exists at {q_path}")
    if q_path.suffix.lower() != ".json":
        raise ValueError(f"question file at {q_path} is not a json file")
    if q_path.stat().st_size==0 :
        raise ValueError("No question data found")
    try:
        with open(q_path,"r",encoding="utf-8") as file:
            data =json.load(file)
            if data in ([],{},None):
                raise  ValueError("No question data found")
            else:
                return data
    except json.JSONDecodeError as exc:
        # log exception
        raise


r=load_question("src/pagerag/eval/eval_set/unanswerable.json")
print(r)