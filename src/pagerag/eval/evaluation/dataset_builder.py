import json
from pathlib import Path
from ragas import EvaluationDataset

def load_generation_pipeline_result(gpipe_resutlt_path:str|Path):
    gpipe_result=[]
    gpipe_resutlt_path = Path(gpipe_resutlt_path)

    if not (gpipe_resutlt_path.is_file() and gpipe_resutlt_path.suffix.lower() == ".jsonl"):
        raise ValueError(f"generation pipeline result path is not a '.jsonl' file , given path : {gpipe_resutlt_path}")
    with open(gpipe_resutlt_path,"r",encoding="utf-8") as file:
        for line in file:
            if line.strip():
                gpipe_result.append(json.loads(line))

    if not gpipe_result:
        raise ValueError("generation pipeline result empty")

    return gpipe_result


def filter_and_map_ragas_sample(g_result :list[dict])->list[dict]:
    key_map = {
        "question":"user_input",
        "context":"retrieved_contexts",
        "generated_answer":"response",
        "ground_truth":"reference"
    }
    required_keys = {"question","context","generated_answer","ground_truth","status"}

    missing_key_marker = {
        i:missing
        for i , item in enumerate(g_result)
        if (missing:= required_keys - item.keys())
    }
    if missing_key_marker:
        raise ValueError(f"Required keys is missing \n index , key_missing \n{missing_key_marker}")
    filtered_non_successful_status =[
        {key_map.get(k,k):v  for k,v in item.items() } for item in g_result if  item["status"] == "success" 
    ] 
    if not filtered_non_successful_status:
        raise ValueError("No single record with status as success")
    return filtered_non_successful_status

def build_ragas_input_dataset(mapped_gen_pipeline_result:list[dict])->EvaluationDataset:
    # automatically handles non key ragas sample values
    return EvaluationDataset.from_list(mapped_gen_pipeline_result)

if __name__ == "__main__":
    p = 'src/pagerag/eval/result/experiment_3/result.jsonl'
    generation_rsult = load_generation_pipeline_result(p)
    print(len(generation_rsult))
    eval_records = filter_and_map_ragas_sample(generation_rsult)
    print(eval_records[0])
    print(len(eval_records))
    ragas_input = build_ragas_input_dataset(eval_records)
    print(len(ragas_input))
    print(ragas_input[0])