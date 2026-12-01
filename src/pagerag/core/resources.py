import chromadb
from chromadb import Collection
from pagerag.core.config import settings
from openai import AsyncOpenAI
from pagerag.retrieval.hybrid import build_bm25_index,BM25State
from dataclasses import dataclass
from contextlib import asynccontextmanager

@dataclass
class AppResources:
    llm_clients:dict
    collection:Collection
    bm25:BM25State

def get_collections():
    chroma_client =chromadb.PersistentClient(path="./doc_db")
    collection =chroma_client.get_or_create_collection("documents",metadata={"hnsw:space":"cosine"})
    return collection

def get_bm25_index(collection:Collection):
    return build_bm25_index(collection)

def get_llm_clients():
    llm_clients={}

    if settings.GEMINI_API_KEY:
        llm_clients["gemini"] = AsyncOpenAI(base_url=settings.GEMINI_BASE_URL,api_key=settings.GEMINI_API_KEY,max_retries=3)

    if settings.OPENAI_API_KEY:
        llm_clients["openai"] = AsyncOpenAI(api_key=settings.OPENAI_API_KEY,max_retries=3)

    llm_clients["ollama"] = AsyncOpenAI(base_url=settings.OLLAMA_BASE_URL,api_key="ollama",max_retries=3)
    return llm_clients

async def close_llm_clients(llm_clients):
    for client in llm_clients.values():
        await client.close()

@asynccontextmanager
async def get_all_resources():
    try:
        coll = get_collections()
        bm25 = get_bm25_index(coll)
        llms = get_llm_clients()
        res = AppResources(llm_clients=llms,collection=coll,bm25=bm25)
        yield res
    finally:
        await close_llm_clients(llms)