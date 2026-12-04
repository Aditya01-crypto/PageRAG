from openai import AsyncOpenAI
from ragas.llms import llm_factory
import instructor
from pagerag.core.config import settings
from pagerag.core.schemas import LLMProvider
from contextlib import asynccontextmanager
from pydantic import BaseModel
import asyncio
from ragas.metrics.collections import Faithfulness
from ragas.llms import InstructorBaseRagasLLM
from ragas import SingleTurnSample


@asynccontextmanager
async def create_judge_client(provider:LLMProvider="ollama"):
    if provider == "ollama":
        client = AsyncOpenAI(api_key="ollama",base_url=settings.OLLAMA_BASE_URL,max_retries=0,timeout=120.0)
    elif provider == "gemini":
        client = AsyncOpenAI(api_key=settings.GEMINI_API_KEY,base_url=settings.GEMINI_BASE_URL,max_retries=0,timeout=120.0)
    elif provider == "openai":
        client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY,max_retries=0,timeout=120.0)
    else:
        raise ValueError(f"Unknown Provider , given provider {provider}")
    try:
        yield client
    finally:
        await client.close()

def create_judge_llm(model_name:str,client:AsyncOpenAI):
    judge_llm = llm_factory(
        model=model_name,
        provider="openai", # openai compatibility endpoint , not the actual model provider
        client=client,
        max_tokens=4096,
        mode = instructor.Mode.MD_JSON,
    )
    return  judge_llm

class RAGASEvaluator:

    def __init__(self,judge_llm:InstructorBaseRagasLLM) -> None:
        self.judge_llm =judge_llm
        self.faithfulness = Faithfulness(llm=self.judge_llm)
        #include other metrics as well

    async def evaluate_sample(self,sample:SingleTurnSample):
        faith_result = await self.faithfulness.ascore(user_input=sample.user_input,response=sample.response,retrieved_contexts=sample.retrieved_contexts)#type: ignore       
        return {"faithfulness":faith_result.value} # more metrics thus the return will have more key and values 







    

if __name__ == "__main__":
    from pagerag.eval.evaluation.dataset_builder import build_ragas_input_dataset, filter_and_map_ragas_sample,load_generation_pipeline_result

    p = 'src/pagerag/eval/result/experiment_3/result.jsonl'
    generation_rsult = load_generation_pipeline_result(p)
    print(len(generation_rsult))

    eval_records = filter_and_map_ragas_sample(generation_rsult)

    samples = build_ragas_input_dataset(eval_records)
    
    async def test_conccurrent_evaluation_on_whole_dataset():

        async with create_judge_client("ollama") as client:
                results=[]
                llm_judge = create_judge_llm("selene-32k:latest",client=client)

                evaluator = RAGASEvaluator(llm_judge)

                total_samples = len(samples)
                batch_size = 4
                i=1
                for start in range(0,total_samples,batch_size):
                    sample_subset = samples[start:start+batch_size]
                    print(f"Processing batch {i} , total question in this batch :  {len(sample_subset)}")
                    tasks = [evaluator.evaluate_sample(sample) for sample in sample_subset ]
                    metric_results = await asyncio.gather(*tasks,return_exceptions=True)
                    results.extend(metric_results)
                    print(f"Batch {i} completed")
                    i+=1

        print("total input data ",len(samples))
        print("total results ",len(results))
        return results
    # later down the logic of combinign result i have to check r in results if r is some form of exception i don't have to consider the question row data like exp id, qid , mode , model  with failed result and fi reuslt successful combine the metadata wtih the result and give model , provider,exp id ,question_id, mode and metrics 
                    
                            
    evaluation_results =asyncio.run(test_conccurrent_evaluation_on_whole_dataset())
    print(evaluation_results)
    print(len(evaluation_results))