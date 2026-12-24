from fastapi import FastAPI,APIRouter,Depends
from pagerag.routers.documents import document_router
from pagerag.core.config import settings
import uvicorn
from contextlib import asynccontextmanager
from pagerag.routers.query import query_router
from pagerag.core.resources import get_all_resources
from pagerag.core.security import verify_api_keys

@asynccontextmanager
async def lifespan(app:FastAPI):
    async with get_all_resources() as resources:
        app.state.llm_clients = resources.llm_clients
        app.state.collection = resources.collection
        app.state.bm25 = resources.bm25
        yield

app = FastAPI(lifespan=lifespan)
protected_routers = APIRouter(dependencies=[Depends(verify_api_keys)])
protected_routers.include_router(document_router)
protected_routers.include_router(query_router)

app.include_router(protected_routers)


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