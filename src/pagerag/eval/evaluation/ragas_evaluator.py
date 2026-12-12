from openai import AsyncOpenAI
from ragas.llms import llm_factory,InstructorBaseRagasLLM
from ragas.embeddings.base import embedding_factory,BaseRagasEmbedding
import instructor
from pagerag.core.config import settings
from pagerag.core.schemas import LLMProvider
from contextlib import asynccontextmanager
from ragas.metrics.collections import Faithfulness,ContextPrecision,ContextRecall,AnswerRelevancy
from ragas import SingleTurnSample
from contextlib import nullcontext
import asyncio

@asynccontextmanager
async def create_client(provider:LLMProvider="ollama"):
    if provider == "ollama":
        client = AsyncOpenAI(api_key="ollama",base_url=settings.OLLAMA_BASE_URL,max_retries=0,timeout=300.0)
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
        max_tokens=8192,
        temperature=0.0,
        mode = instructor.Mode.MD_JSON,
        frequency_penalty=0.3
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
        self.embedding_model = embedding_model

        self.faithfulness = Faithfulness(llm=self.judge_llm)
        self.context_precision = ContextPrecision(self.judge_llm)
        self.context_recall = ContextRecall(llm=self.judge_llm)
        if self.embedding_model:
            self.answer_relevancy =AnswerRelevancy(llm=self.judge_llm,embeddings=self.embedding_model)

    async def evaluate_sample(self,sample:SingleTurnSample,semaphore:asyncio.Semaphore|None = None)->dict:
        ctx = semaphore if semaphore is not None else nullcontext()
        async with ctx:
            scores ={}
            faith_result = await self.faithfulness.ascore(user_input=sample.user_input,response=sample.response,retrieved_contexts=sample.retrieved_contexts)#type: ignore

            scores["faithfulness"] = faith_result.value
            
            c_precision_result =await self.context_precision.ascore(user_input=sample.user_input,reference=sample.reference,retrieved_contexts=sample.retrieved_contexts)#type:ignore

            scores["context_precision"] = c_precision_result.value

            c_recall_result = await self.context_recall.ascore(user_input=sample.user_input,reference=sample.reference,retrieved_contexts=sample.retrieved_contexts)#type:ignore
            scores["context_recall"] = c_recall_result.value

            if self.embedding_model:
                answer_relevancy_score = await self.answer_relevancy.ascore(user_input=sample.user_input,response=sample.response)#type:ignore 
                scores["answer_relevancy"] = answer_relevancy_score.value
            
            return scores 

        