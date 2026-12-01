from pagerag.generation.llm import ask_llm,ask_llm_stream
from pagerag.retrieval.retrieve import retrieve_relevant_chunk
from fastapi import Request
from pagerag.core.schemas import QueryRequest,QueryResponse
from fastapi import HTTPException
import asyncio
from chromadb import Collection
from pagerag.retrieval.hybrid import BM25State


async def execute_query(query_req:QueryRequest,llmclients:dict,collection:Collection,bm25state:BM25State)->QueryResponse:
    query=query_req.query.strip()
    limit = query_req.top_k

    provider = query_req.provider
    client = llmclients.get(provider,None)
    if not client:
        raise HTTPException(400,"Couldn't find client")
    model = query_req.model
    context,sources = await asyncio.to_thread(retrieve_relevant_chunk,collection,bm25state,query,fetch_limit=query_req.fetch_k,top_k=limit,mode=query_req.mode)
    if not context:
        raise HTTPException(400,"The search is empty. Please upload and process a document first")
    result = await ask_llm(context,sources,client,query,model)
    return result

async def execute_query_stream(query_req:QueryRequest,llmclients:dict,collection:Collection,bm25state:BM25State):
    query = query_req.query.strip()
    limit = query_req.top_k

    provider = query_req.provider
    client = llmclients.get(provider,None)
    if not client:
        raise HTTPException(400,"Couldn't find client")
    model = query_req.model   
    context,sources = await asyncio.to_thread(retrieve_relevant_chunk,collection,bm25state,query,fetch_limit=query_req.fetch_k,top_k=limit,mode=query_req.mode)
    if not context:
        raise HTTPException(400,"The search is empty. Please upload and process a document first")

    event_coroutine = await ask_llm_stream(context,sources,client,query,model,query_req.token_limit)

    return event_coroutine