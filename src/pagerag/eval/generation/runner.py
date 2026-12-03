'''Orchestration layer , passes the configuration '''
from pathlib import Path
from pagerag.eval.generation.experiment_manager import create_experiment_dir
from pagerag.eval.generation.experiment_config import ExperimentConfig
from pagerag.eval.generation.result_writer  import save_experiment_config,save_result
from pagerag.eval.generation.dataset_loader import load_question_dataset
from pagerag.eval.generation.rag_adapter import RAGAdapter
from pagerag.core.resources import get_all_resources
from pagerag.core.schemas import QueryRequest,QueryResponse
import asyncio
from datetime import datetime,timezone
import yaml
#CONFIG
provider ="ollama"
modes = ["vector_only","hybrid","hybrid_rerank"]
models = ["gpt-oss:20b","qwen3:14b"]
gen = {"top_k":8,"fetch_k":20,"token_limit":2000}
eval = {"judge_model":"atla/selene-mini:q8_0","embedding_model":"bge-m3:latest"}
dataset = Path('src/pagerag/eval/eval_set/test_eval.json')


# helper function
def get_experiment_config(expconfig_path:str|Path):
    expconfig_path = Path(expconfig_path)
    if  not (expconfig_path.is_file() and expconfig_path.suffix.lower() in {".yaml",".yml"}):
        raise ValueError(f"Given path is not a yaml file, path:{expconfig_path}")
    try:
        with open(expconfig_path,"r",encoding="utf-8") as file:
            config =yaml.safe_load(file)
    except yaml.YAMLError as e:
        raise ValueError(f"Syntax error in YAML File '{expconfig_path}' : {e}") from e
    return ExperimentConfig(**config)

# helper function
def get_query_config(exp_config:ExperimentConfig):
    config_template = exp_config.generation_config.model_dump()
    config_template["provider"] = exp_config.provider
    
    return config_template

async def run_experiment(destination:Path,exp_config:ExperimentConfig):
    # first save the experiment configuration
    save_experiment_config(destination,exp_config)    
    q_path= exp_config.dataset
    eval_dataset = load_question_dataset(q_path)
    query_template = get_query_config(exp_config)
    models = exp_config.models
    modes = exp_config.modes
   
    experiment_id = destination.name
     # assumes status is success , changes to fail if err
    async with get_all_resources() as app_resources:
        adapter = RAGAdapter(app_resources)
        print(f"Generation Pipeline : \n")

        for model in models:
            
            print(f"Currently Running Model : {model} ")
            query_template["model"]=model

            for mode in modes:
                
                print(f" MODE : {mode} ")
                query_template["mode"] = mode
                batch_size = 4

                for start  in range(0,len(eval_dataset),4):
                    
                    tasks =[]
                    data_subset = eval_dataset[start:start+batch_size]
                    query_subset =[q["question"] for q in data_subset ]
                    question_templates = [query_template.copy() for _ in query_subset] 
                    
                    for i in range(len(query_subset)):

                        template = question_templates[i]
                        template["query"] = query_subset[i]

                    query_req_objects = [QueryRequest(**temp) for temp in question_templates]

                    for qr_obj in query_req_objects:
                        tasks.append(adapter.generate(qr_obj))

                    task_results :list[tuple[QueryResponse,float]|BaseException] = await asyncio.gather(*tasks,return_exceptions=True)

                    for i in range (len(task_results)):

                        result:dict={}
                        t_result = task_results[i]
                        question_data = data_subset[i]
                        result.update(question_data)
                        if isinstance(t_result,BaseException):
                            result["error"]= str(t_result) or type(t_result).__name__
                            result["status"]="failed"
                        else:
                            result["error"] =None
                            result["status"]="success"

                        llmresponse ,latency = t_result if isinstance(t_result,tuple) else ({},None)
                        llmresponse_in_dict = llmresponse.model_dump() if isinstance(llmresponse,QueryResponse) else {}
                        result["generated_answer"] = llmresponse_in_dict.get("answer",None)
                        result["sources"] = llmresponse_in_dict.get("sources",None)
                        result["completion_timestamp"] = datetime.now(timezone.utc).isoformat()
                        result["context"] = llmresponse_in_dict.get('context',None)
                        result["latency"] = latency
                        result["model"] = model
                        result["provider"] = provider
                        result["mode"] = mode

                        saved_result_path =await save_result(result,save_dir=destination)



    print(f"Saved results in {saved_result_path}")
if __name__ == "__main__":
    async def orchestrate():
        exp_config = get_experiment_config("src/pagerag/eval/configs/default.yaml")        
        print(exp_config)
        # exp_dir = create_experiment_dir()
        # await run_experiment(destination=exp_dir,exp_config=exp_config)
asyncio.run(orchestrate())