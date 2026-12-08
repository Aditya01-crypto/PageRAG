from pathlib import Path
import asyncio
from pagerag.core.schemas import QueryRequest,QueryResponse
from pagerag.eval.generation.experiment_config import ExperimentConfig
from pagerag.core.resources import get_all_resources
from pagerag.eval.recovery_utils import load_recovery_config,save_recovery_result,load_result,gen_unique_key
from pagerag.eval.generation.rag_adapter import RAGAdapter
from pagerag.core.resources import get_all_resources
from datetime import datetime,timezone


async def recover_failed_results(gen_result_path:Path,exp_config:ExperimentConfig):

    gen_result = load_result(gen_result_path)
    gen_config = exp_config.generation_config.model_dump()
    required_keys_for_query = {"question","provider","model","mode"}
    failed_results :list[dict] = [r for r in gen_result if r["status"]!='success' and gen_unique_key in r]
    if not failed_results:
        print("No Failed Results found")
        return
     
    failed_result_ids =[failed_result.get(gen_unique_key) for failed_result in failed_results]
    print(f"Total failed generation result: ",len(failed_results))

    query_templates = [{k:v for k,v in item.items() if k in required_keys_for_query} for item in failed_results]
    print(query_templates)

    for template in query_templates:
        template.update(gen_config)

    queries = [QueryRequest(query=query.pop("question"),**query) for query in query_templates]

    failed_count=0
    failed_retries=[]
    success_count=0
    batch_size=4
    result_container=[]
    async with get_all_resources() as resource:
        rag_adapter = RAGAdapter(resource)

        for start in range(0,len(queries),batch_size):
            failed_subset = failed_results[start:start+batch_size]
            query_subset = queries[start:start+batch_size]
            task = [rag_adapter.generate(query)for query in query_subset]
            subset_result = await asyncio.gather(*task,return_exceptions= True)

            for result_index in range(len(subset_result)):
                result ={}   
                result.update(failed_subset[result_index])
                task_result= subset_result[result_index]             
                if isinstance(task_result,Exception):
                    result["error"]= str(task_result) or type(task_result).__name__
                    result["status"]="failed"
                    failed_retries.append(result.get(gen_unique_key))
                    failed_count+=1
                elif  isinstance(task_result,BaseException):
                    raise task_result
                else:
                    result["error"]= None
                    result['status']= "success"
                    success_count+=1
                    llm_response ,latency = task_result
                    result["latency"] = latency
                    result["generated_answer"] = llm_response.answer
                    result["context"] = llm_response.context
                    result["source"] = llm_response.sources
                    result["completion_timestamp"] = datetime.now(timezone.utc).isoformat()
                result_container.append(result)
    print(f"Total successful recovery out of failed task: ",success_count,"/",failed_count)

    if failed_count:
        print("Failed task by thier unique_id:\n")
        print(failed_retries)

    if success_count>0:
        print(f"Saving recovery result\n")
 
    else:
        print("No successful result to save,but still saving for recent error information")

    save_recovery_result(gen_result_path,failed_result_ids,recovered_results=result_container,unique_key=gen_unique_key)
    print("Updated generation_pipeline result with recovery result")

if __name__ == "__main__":
    exp_config = load_recovery_config("src/pagerag/eval/result/experiment_1")
    # prev_gen_result = get_previous_generation_result_path("src/pagerag/eval/result/experiment_1")
    # print(prev_gen_result)
    # print(exp_config)
    dummy_gen_result_path = Path("src/pagerag/eval/result/experiment_2/dummy_generation_reslt.jsonl")
    asyncio.run(recover_failed_results(dummy_gen_result_path,exp_config))