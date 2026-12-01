from fastapi import FastAPI,Request
from pagerag.routers.documents import router
from pagerag.core.config import settings
import uvicorn
from contextlib import asynccontextmanager
from pagerag.routers.query import query_router
from pagerag.core.resources import get_all_resources

@asynccontextmanager
async def lifespan(app:FastAPI):
    async with get_all_resources() as resources:
        app.state.llm_clients = resources.llm_clients
        app.state.collection = resources.collection
        app.state.bm25 = resources.bm25
        yield

app = FastAPI(lifespan=lifespan)
app.include_router(router)
app.include_router(query_router)

reload = settings.DEBUG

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