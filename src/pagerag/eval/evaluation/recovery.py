from pagerag.eval.recovery_utils import load_recovery_config,save_recovery_result,load_result,eval_unique_key,gen_unique_key
import asyncio
from pathlib import Path
from pagerag.eval.generation.experiment_config import ExperimentConfig
from pagerag.eval.evaluation.dataset_builder import build_ragas_input_dataset, filter_and_map_ragas_sample
from pagerag.eval.evaluation.ragas_evaluator import RAGASEvaluator,create_judge_llm,create_client,create_embedding_model
from pagerag.eval.generation.experiment_config import get_experiment_config

async def recover_evalfailed_results(gen_result_path:Path,eval_result_path:Path,exp_config:ExperimentConfig):

    gen_result = load_result(gen_result_path)
    eval_result = load_result(eval_result_path)
    final_result=[]
    eval_config = exp_config.eval_config
    judge_provider = eval_config.provider
    judge_model  = eval_config.judge_model
    embedding_model_name = eval_config.embedding_model

    required_keys_to_recover_failed_eval = {gen_unique_key,eval_unique_key}

    failed_results :list[dict] = [r for r in eval_result if r["evaluation_status"]!='success' and   required_keys_to_recover_failed_eval <= r.keys()]

    if not failed_results:
        print("No Failed Results found")
        return
    failed_eval_result_id=[]
    failed_eval_result_gr_id=set()
    for r in failed_results:
        failed_eval_result_id.append(r.get(eval_unique_key))
        failed_eval_result_gr_id.add(r.get(gen_unique_key))

    gen_results_to_evaluate =[item for item in gen_result if item.get(gen_unique_key) in failed_eval_result_gr_id] 
    print(f"Total Generation results to evaluate :",len(gen_results_to_evaluate))
    filtered_gen_results_to_evaluate = filter_and_map_ragas_sample(gen_results_to_evaluate)
    print(f"Total successful records for building evaluation dataset: ",len(filtered_gen_results_to_evaluate))

    if len(failed_results) != len(filtered_gen_results_to_evaluate):
        raise ValueError("generation results that have failed ")

    evaluation_dataset = build_ragas_input_dataset(filtered_gen_results_to_evaluate)
    total_samples = len(evaluation_dataset)
    batch_size =4
    batch_id =1
    failed_eval_lookup = {
    r[gen_unique_key]: r
    for r in failed_results
    }
    
    async with create_client(judge_provider) as llmclient:
        judge_llm = create_judge_llm(judge_model,client=llmclient)
        embedding_model = create_embedding_model(embedding_model_name,client=llmclient)
        evaluator = RAGASEvaluator(judge_llm=judge_llm,embedding_model=embedding_model)

        metric_result_container=[]
        for start in range(0,total_samples,batch_size):
            sample_subset = evaluation_dataset[start:start+batch_size]
            question_subset = filtered_gen_results_to_evaluate[start:start+batch_size]
            print(f"Processing batch {batch_id} , total question in this batch :  {len(sample_subset)}")

            tasks = [evaluator.evaluate_sample(sample) for sample in sample_subset ]#type: ignore
            metric_results = await asyncio.gather(*tasks,return_exceptions=True)

            metric_result_container.extend(metric_results)
            print(f"Batch {batch_id} completed")
            batch_id+=1

        for i in range(len(metric_result_container)):
            result={}
            gen_record = filtered_gen_results_to_evaluate[i]
            eval_record = failed_eval_lookup[gen_record[gen_unique_key]]
            result.update(eval_record)
            metric_result = metric_result_container[i]
            if isinstance(metric_result,Exception):
                result["evaluation_status"] = "failed"
                result["evaluation_error"] = f"{type(metric_result).__name__}: {metric_result}"
            elif isinstance(metric_result,BaseException):
                raise metric_result
            else:
                result["evaluation_status"] =  "success"
                result["evaluation_error"] = None
                result.update(metric_result)

            final_result.append(result)
        

    save_recovery_result(eval_result_path,failed_eval_result_id,recovered_results=final_result,unique_key=eval_unique_key)
    print("Updated evaluation_pipeline's result with recovery result")







if __name__ == "__main__":
    gen =Path("src/pagerag/eval/result/experiment_3/generation_result.jsonl")
    eval_pat = Path("src/pagerag/eval/result/experiment_3/dummyscore.jsonl")
    config = get_experiment_config()
    asyncio.run(recover_evalfailed_results(gen_result_path=gen,eval_result_path=eval_pat,exp_config=config))