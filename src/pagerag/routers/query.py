from fastapi import APIRouter, Request, HTTPException
from fastapi.responses import StreamingResponse
from pagerag.core.config import limiter
from pagerag.core.schemas import QueryRequest, QueryResponse
from pagerag.retrieval.retrieve import retrieve_relevant_chunk
import asyncio
from pagerag.core.config import settings
from pagerag.service.rag import execute_query,execute_query_stream


query_router = APIRouter(prefix='/query',tags=['query'])

@query_router.post('/',response_model=QueryResponse,response_model_exclude_none=True)
@limiter.limit('10/minute',)
async def ask_query(request:Request,query_req:QueryRequest):
    llmclients: dict = request.app.state.llm_clients
    collection = request.app.state.collection
    bm25state = request.app.state.bm25
    query_result = await execute_query(query_req,llmclients,collection,bm25state)
    return query_result

@query_router.post('/stream')
@limiter.limit('10/minute')
async def ask_query_stream_rsp(request:Request,query_req:QueryRequest):
    llmclients: dict = request.app.state.llm_clients
    collection = request.app.state.collection
    bm25state = request.app.state.bm25    
    generator = await execute_query_stream(query_req,llmclients,collection,bm25state)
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

