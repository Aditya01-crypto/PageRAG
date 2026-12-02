'''Orchestration layer , passes the configuration '''
from pathlib import Path
from pagerag.eval.generation.experiment_manager import create_experiment_dir
from pagerag.eval.generation.experiment_config import ExperimentConfig
from pagerag.eval.generation.result_writer  import save_experiment_config
from pagerag.eval.generation.dataset_loader import load_question_dataset
from pagerag.eval.generation.rag_adapter import RAGAdapter
from pagerag.core.resources import get_all_resources
from pagerag.core.schemas import QueryRequest,QueryResponse
import asyncio

#CONFIG
provider ="ollama"
modes = ["vector_only","hybrid","hybrid_rerank"]
models = ["gpt-oss:20b","qwen3:14b"]
gen = {"top_k":8,"fetch_k":20,"token_limit":2000}
eval = {"judge_model":"atla/selene-mini:q8_0","embedding_model":"bge-m3:latest"}
dataset = Path('src/pagerag/eval/eval_set/unanswerable.json')


# helper function
def get_experiment_config():
    return ExperimentConfig(provider=provider,models=models,modes=modes,generation_config=gen,evals_config=eval,dataset=dataset)#type: ignore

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
    app_resources = get_all_resources()
    query_template = get_query_config(exp_config)
    adapter = RAGAdapter(app_resources)#type: ignore
    total_questions = len(eval_dataset)
    models = exp_config.models
    modes = exp_config.modes
    total_loop = (total_questions//4 )+1
    result :dict = {}
    experiment_id = destination.name

    result["experiment_id"] = experiment_id
    result["error"] = None
    for model in models:
        query_template["model"]=model
        result["model"]=model
        for mode in modes:
            query_template["mode"] = mode
            result["mode"]=mode
            for loop in range(total_loop):
                tasks =[]
                data_subset = eval_dataset[:4]
                query_subset =[q["question"] for q in data_subset ]
                question_templates = [query_template] * len(query_subset)
                
                for i in range(len(query_subset)):
                    template = question_templates[i]
                    template["query"] = query_subset[i]

                query_req_objects = [QueryRequest(**temp) for temp in question_templates]

                for qr_obj in query_req_objects:
                    tasks.append(adapter.generate(qr_obj))

                task_results :list[tuple[QueryResponse,float]|BaseException] = await asyncio.gather(*tasks,return_exceptions=True)

                for t_result in task_results:
                    if isinstance(t_result,BaseException):
                        result["error"]= str(t_result) or type(t_result).__name__
                    llmresponse ,latency = t_result if isinstance(t_result,tuple) else ({},None)
                    llmresponse_in_dict = llmresponse.model_dump() if isinstance(llmresponse,QueryResponse) else {}
                    result["generated_answer"] = llmresponse_in_dict.get("answer",None)
                    result["sources"] = llmresponse_in_dict.get("sources",None)

                result["error"]= None # reset error state to None
