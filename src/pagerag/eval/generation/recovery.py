from pathlib import Path
from pagerag.eval.evaluation.dataset_builder import load_generation_pipeline_result
import asyncio
from pagerag.core.schemas import QueryRequest,QueryResponse
from pagerag.eval.generation.experiment_config import ExperimentConfig
from pagerag.core.resources import get_all_resources
from pagerag.eval.recovery_utils import load_recovery_config,get_previous_generation_result_path


async def recover_failed_results(gen_result_path:Path,exp_config:ExperimentConfig):

    gen_result = load_generation_pipeline_result(gen_result_path)
    gen_config = exp_config.generation_config.model_dump()
    print(gen_config)
    required_keys_for_query = {"question","provider","model","mode"}
    failed_results :list[dict] = [r for r in gen_result if r["status"]!='success']
    query_templates = [{k:v for k,v in item.items() if k in required_keys_for_query} for item in failed_results]
    print(query_templates)

    for template in query_templates:
        template.update(gen_config)



if __name__ == "__main__":
    exp_config = load_recovery_config("src/pagerag/eval/result/experiment_1")
    prev_gen_result = get_previous_generation_result_path("src/pagerag/eval/result/experiment_1")
    print(prev_gen_result)
    print(exp_config)

    asyncio.run(recover_failed_results(prev_gen_result,exp_config))