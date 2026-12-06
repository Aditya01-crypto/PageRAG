from openai import AsyncOpenAI
from ragas.llms import llm_factory,InstructorBaseRagasLLM
from ragas.embeddings.base import embedding_factory,BaseRagasEmbedding
import instructor
from pagerag.core.config import settings
from pagerag.core.schemas import LLMProvider
from contextlib import asynccontextmanager
import asyncio
from ragas.metrics.collections import Faithfulness
from ragas import SingleTurnSample


@asynccontextmanager
async def create_client(provider:LLMProvider="ollama"):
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

def create_judge_llm(model_name:str,client:AsyncOpenAI)->InstructorBaseRagasLLM:
    judge_llm = llm_factory(
        model=model_name,
        provider="openai", # openai compatibility endpoint , not the actual model provider
        client=client,
        max_tokens=4096,
        mode = instructor.Mode.MD_JSON,
    )
    return  judge_llm

def create_embedding_model(model_name:str,client:AsyncOpenAI)->BaseRagasEmbedding:
    embedding_model = embedding_factory(
        provider="openai",
        model=model_name,
        client=client
    )
    return embedding_model#type: ignore

class RAGASEvaluator:

    def __init__(self,judge_llm:InstructorBaseRagasLLM,embedding_model:BaseRagasEmbedding|None=None) -> None:
        self.judge_llm =judge_llm
        self.faithfulness = Faithfulness(llm=self.judge_llm)
        self.embedding_model = embedding_model
        #include other metrics as well
        # if embedding_model then calculate metrics like answer relevancy 
    async def evaluate_sample(self,sample:SingleTurnSample):
        faith_result = await self.faithfulness.ascore(user_input=sample.user_input,response=sample.response,retrieved_contexts=sample.retrieved_contexts)#type: ignore       
        return {"faithfulness":faith_result.value} # more metrics thus the return will have more key and values 

