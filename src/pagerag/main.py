from fastapi import FastAPI,Request
from pagerag.routers.documents import router
from pagerag.core.config import settings
import uvicorn
from contextlib import asynccontextmanager
from pagerag.routers.query import query_router
from pagerag.core.resources import get_bm25_index,get_collections,get_llm_clients,close_llm_clients
import os
@asynccontextmanager
async def lifespan(app:FastAPI):
    app.state.llm_clients = get_llm_clients()
    app.state.collection = get_collections()
    app.state.bm25 = get_bm25_index(app.state.collection)

    yield
    await close_llm_clients(app.state.llm_clients)

app = FastAPI(lifespan=lifespan)
app.include_router(router)
app.include_router(query_router)

reload = os.getenv('RELOAD','False').lower() in ('true','t','y','1')

def start():
    uvicorn.run(app="pagerag.main:app",host='127.0.0.1',port=8000,reload=reload)

@app.get('/')
def index(): 
    endpoint ={
        "intro": "GET /",
        "docs" : 'GET /docs',
        "documents" : 'GET /documents',
        "delete" : "DELETE /documents/{name}",
        "upload" : "POST /documents/upload",
        "query" : "POST /query",
        "stream query" : "POST /query/stream"
    }
    return  endpoint


if __name__ == '__main__':
    start()