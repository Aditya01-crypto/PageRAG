from openai import AsyncOpenAI
from ragas.llms import llm_factory
import instructor
from pagerag.core.config import settings
from pagerag.core.schemas import LLMProvider
from contextlib import asynccontextmanager
from pydantic import BaseModel
import asyncio

@asynccontextmanager
async def create_judge_client(provider:LLMProvider="ollama"):
    if provider == "gemini":
        client = AsyncOpenAI(api_key=settings.GEMINI_API_KEY,base_url=settings.GEMINI_BASE_URL,max_retries=0,timeout=120.0)
    elif provider == "openai":
        client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY,max_retries=0,timeout=120.0)
    else:
        client = AsyncOpenAI(api_key="ollama",base_url=settings.OLLAMA_BASE_URL,max_retries=0,timeout=120.0)
    try:
        yield client
    finally:
        await client.close()

def create_judge_llm(model_name:str,client:AsyncOpenAI):
    judge_llm = llm_factory(
        model=model_name,
        provider="openai", # openai compatibility endpoint , not the actual model provider
        client=client,
        mode = instructor.Mode.MD_JSON
    )
    return  judge_llm



class TrailRequest(BaseModel):
    status:str
    message:str        

if __name__ == "__main__":
    async def test_judg_llm():
        async with create_judge_client("ollama") as client:
            llm_judge = create_judge_llm("atla/selene-mini:q8_0 ",client=client)
            response = await llm_judge.agenerate(
                prompt= "Respond with status 'ok' and a short greeting",
                response_model= TrailRequest
            )
            print(f"Result :\n",response)

    asyncio.run(test_judg_llm())