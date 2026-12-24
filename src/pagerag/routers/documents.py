from fastapi import APIRouter,File,UploadFile,HTTPException,Request
from pagerag.core.config import UPLOAD_DIR
import shutil
from pathlib import Path
from math import ceil
from pagerag.service.vectorstore import add_document,list_document,delete_document
from pagerag.retrieval.hybrid import build_bm25_index
from pagerag.service.extract import is_supported
from contextlib import contextmanager
import asyncio

@contextmanager 
def cleanup_after(path:Path):
    try :
        yield path
    finally:
        path.unlink(missing_ok=True)
document_router = APIRouter(prefix='/documents',tags=['documents'])
UPLOAD_DIR.mkdir(exist_ok=True,parents=True)

async def file_validation(file:UploadFile):
    size_threshold = 20 # safety feature : files greater than threshold not entertained
    if not file.filename:
        raise HTTPException(404,'Got None')

    filename=Path(file.filename)

    if  not(is_supported(filename)):
        raise HTTPException(400,"File format not supported")

    content= await file.read()
    size_inmb = ceil(len(content)/1048576) # 1048576 bytes = 1mb
    if size_inmb>size_threshold:
        raise HTTPException(400,f"File size should be of {size_threshold} or less")
    await file.seek(0)
    return  filename.name # input sanitation against '../../evil.pdf' or absolute path from user ends 

@document_router.post('/upload')
async def upload_document(request:Request,file:UploadFile=File(...)):
    filename = await file_validation(file)
    collection = request.app.state.collection
    filepath=UPLOAD_DIR/filename 

    with cleanup_after(filepath):
        with filepath.open("wb") as buffer:
            await asyncio.to_thread(shutil.copyfileobj,file.file,buffer)
        response = await add_document(collection,filepath)
    if response:
        request.app.state.bm25 = await asyncio.to_thread(build_bm25_index,collection)
        return response
    else:
        raise HTTPException(400,"File has no extractable content!")

@document_router.get('/')
def show_documents(request:Request,skip:int=0,limit:int=10):
    collection = request.app.state.collection
    result = list_document(collection) 
    if result:
        if len(result)>skip:
            return result[skip:limit+skip]
    return[] 

@document_router.delete('/{doc_name}')
def remove_document(request:Request,doc_name:str):
    collection = request.app.state.collection
    result=delete_document(collection,doc_name)
    if result:
        request.app.state.bm25 =  build_bm25_index(collection)
        return {"Message":f"{doc_name} deleted succesfully","Chunks Removed":result}
    else:
        raise HTTPException(404,f"Document '{doc_name}' not found")
     