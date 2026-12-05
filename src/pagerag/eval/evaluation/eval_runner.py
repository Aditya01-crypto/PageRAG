from pagerag.eval.evaluation.dataset_builder import build_ragas_input_dataset, filter_and_map_ragas_sample,load_generation_pipeline_result
from pathlib import Path
from pagerag.eval.generation.experiment_config import EvalConfig
from pagerag.eval.evaluation.ragas_evaluator import RAGASEvaluator,create_judge_llm,create_judge_client
from pagerag.eval.evaluation.result_writer import save_metric_result
from pagerag.core.schemas import  LLMProvider
import asyncio

async def run_eval(gen_pipe_result_path:Path|str,eval_config:EvalConfig,destination_dir:Path|str):
    destination_dir = Path(destination_dir)
    if not destination_dir.is_dir():
        raise ValueError(f"Given destination directory path doesn't exists, given path: {destination_dir}")

    generation_pipeline_result = load_generation_pipeline_result(gen_pipe_result_path)
    print(f"Total records of Generation Pipeline Result: ",len(generation_pipeline_result))
    filtered_gpipe_result = filter_and_map_ragas_sample(generation_pipeline_result)
    print(f"Total successful records for building evaluation dataset: ",len(filtered_gpipe_result))

    evaluation_dataset = build_ragas_input_dataset(filtered_gpipe_result)
    
    if len(evaluation_dataset)<1:
        raise ValueError("Not enough data to run evaluation ")

    judge_provider : LLMProvider = eval_config.provider
    judge_model  = eval_config.judge_model
    embedding_model = eval_config.embedding_model

    async with create_judge_client(judge_provider) as llmclient:
        judge_llm = create_judge_llm(judge_model,client=llmclient)
        evaluator = RAGASEvaluator(judge_llm=judge_llm)
        
        total_samples = len(evaluation_dataset)
        batch_size = 4
        batch_id=1

        for start in range(0,total_samples,batch_size):
            metric_result_container=[]
            sample_subset = evaluation_dataset[start:start+batch_size]
            question_subset = filtered_gpipe_result[start:start+batch_size]
            print(f"Processing batch {batch_id} , total question in this batch :  {len(sample_subset)}")

            tasks = [evaluator.evaluate_sample(sample) for sample in sample_subset ]#type: ignore
            metric_results = await asyncio.gather(*tasks,return_exceptions=True)

            metric_result_container.extend(metric_results)
            print(f"Batch {batch_id} completed")

            print(f"Saving result of batch {batch_id}")

            for i in range(len(metric_result_container)):
                result ={}
                question_data = question_subset[i]
                result["exp_id"] = question_data["exp_id"] 
                result["question_id"] = question_data["question_id"] # purposefully get error if these important metadata is wrong , although filter_and_map_ragas_sample does that but still in case 
                result["provider"] = question_data['provider']
                result["model"] = question_data["model"]
                result["mode"] = question_data["mode"]

                metric_result = metric_result_container[i]
                if isinstance(metric_result,Exception):
                    result["evaluation_status"] = "failed"
                    result["evaluation_error"] = f"{type(metric_result).__name__}: {metric_result}"
                else:
                    result.update(metric_result)

                await save_metric_result(result,destination_dir)
            print(f"Batch {batch_id}  result saved! ")
            batch_id+=1


if __name__ == "__main__":
    from pagerag.eval.generation.experiment_config import get_experiment_config

    gen_result_path = "src/pagerag/eval/result/experiment_1/generation_result.jsonl"
    config = get_experiment_config("src/pagerag/eval/configs/default.yaml")
    eval_config = config.eval_config
    exp_dir = Path("src/pagerag/eval/result/experiment_1")
    asyncio.run(run_eval(gen_result_path,eval_config,exp_dir))