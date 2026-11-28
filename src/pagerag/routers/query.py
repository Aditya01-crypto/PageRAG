from fastapi import APIRouter, Request, HTTPException
from fastapi.responses import StreamingResponse
from openai import AsyncOpenAI
from pagerag.llm import ask_llm,ask_llm_stream
from pagerag.config import limiter
from pagerag.schemas import QueryRequest, QueryResponse
from pagerag.retrieve import retrieve_relevant_chunk
import os
import asyncio
from pagerag.config import settings

query_router = APIRouter(prefix='/query',tags=['query'])

@query_router.post('/',response_model=QueryResponse,response_model_exclude_none=True)
@limiter.limit('10/minute',)
async def ask_query(request:Request,query_req:QueryRequest):
    llmclients: dict = request.app.state.llm_clients
    collection = request.app.state.collection
    bm25state = request.app.state.bm25
    query=query_req.query.strip()
    limit = query_req.top_k

    provider = query_req.provider
    client = llmclients.get(provider,None)
    model = query_req.model
    if not client:
        raise HTTPException(400,"Couldn't find client")
    model = query_req.model
    context,sources = await asyncio.to_thread(retrieve_relevant_chunk,collection,bm25state,query,fetch_limit=query_req.fetch_k,top_k=limit,mode=query_req.mode)
    if not context:
        raise HTTPException(400,"The search is empty. Please upload and process a document first")
    result = await ask_llm(context,sources,client,query,model)
    return result

@query_router.post('/stream')
@limiter.limit('10/minute')
async def ask_query_stream_rsp(request:Request,query_req:QueryRequest):
    llmclients: dict = request.app.state.llm_clients
    collection = request.app.state.collection
    bm25state = request.app.state.bm25

    query = query_req.query
    limit = query_req.top_k

    provider = query_req.provider
    client = llmclients.get(provider,None)
    if not client:
        raise HTTPException(400,"Couldn't find client")
    model = query_req.model   
    context,sources = await asyncio.to_thread(retrieve_relevant_chunk,collection,bm25state,query,fetch_limit=query_req.fetch_k,top_k=limit,mode=query_req.mode)
    if not context:
        raise HTTPException(400,"The search is empty. Please upload and process a document first")
    generator = await ask_llm_stream(context,sources,client,query,model,query_req.token_limit)
    return StreamingResponse(
        generator,
        media_type='text/event-stream',
        headers={
            "Cache-Control":"no-cache",
            "X-Accel-Buffering":"no"
        }
    )

if settings.DEBUG:
    @query_router.post('/chunks')
    async def show_chunks(request:Request,query_req:QueryRequest):
        collection = request.app.state.collection
        bm25state = request.app.state.bm25
        data = await asyncio.to_thread(retrieve_relevant_chunk,collection,bm25state,query_req.query,fetch_limit=query_req.fetch_k,top_k=query_req.top_k,mode=query_req.mode)
        
        return {"data":str(data)}

