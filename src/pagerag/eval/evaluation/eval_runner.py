from pagerag.eval.evaluation.dataset_builder import build_ragas_input_dataset, filter_and_map_ragas_sample,load_generation_pipeline_result
from pathlib import Path
from pagerag.eval.generation.experiment_config import EvalConfig
from pagerag.eval.evaluation.ragas_evaluator import RAGASEvaluator,create_judge_llm,create_client,create_embedding_model
from pagerag.eval.evaluation.result_writer import save_metric_result
from pagerag.core.schemas import  LLMProvider
import asyncio
import uuid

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
    embedding_model_name = eval_config.embedding_model

    async with create_client(judge_provider) as llmclient:
        judge_llm = create_judge_llm(judge_model,client=llmclient)
        embedding_model = create_embedding_model(embedding_model_name,client=llmclient)
        evaluator = RAGASEvaluator(judge_llm=judge_llm,embedding_model=embedding_model)
        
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
                result["question_type"] = question_data["type"]
                result["provider"] = question_data['provider']
                result["model"] = question_data["model"]
                result["mode"] = question_data["mode"]
                result["gr_id"] = question_data["gr_id"]
                result["er_id"] = str(uuid.uuid4())

                metric_result = metric_result_container[i]
                if isinstance(metric_result,Exception):
                    result["evaluation_status"] = "failed"
                    result["evaluation_error"] = f"{type(metric_result).__name__}: {metric_result}"
                else:
                    result["evaluation_status"] =  "success"
                    result.update(metric_result)

                eval_result_path = await save_metric_result(result,destination_dir)
            print(f"Batch {batch_id}  result saved! ")
            batch_id+=1

    print(f"Saved evaluation results at {eval_result_path}")
    return eval_result_path
