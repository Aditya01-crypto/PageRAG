from fastapi import HTTPException
from pagerag.llm import ask_llm
from pagerag.schemas import QueryResponse
redo=bool # logic accurate  alias
import asyncio
from httpx import AsyncClient
from dataclasses  import dataclass

@dataclass
class LlmCallParms:
    context:list[str]
    sources:list[str]
    client:AsyncClient
    query:str
    t_limit:int
    c_limit:int

# token configuration and chunk configuration
token_config={"multi_chunk":(8,2000),"semantic":(5,1200),"exact_term":(5,1200)} #(top_k,maxtokens)

#retry helper functions
def analyze_429_error(err:HTTPException)->redo:
    err_msg = (err.detail).lower()
    print("429: ",err_msg)
    if "billing" in err_msg and "plan" in err_msg:#quota exhausted no point in retrying
        return False
    elif "minute" in err_msg :
        return True
    return True #assumes unknown 429 error is rate limiting.


def should_retry(err:HTTPException)->redo:
    retry_status_codes ={408,500,503,504}
    if err.status_code ==429:
        return analyze_429_error(err)
    elif err.status_code in retry_status_codes:
        print(err.detail)
        return True
    return False

async def retry_handler(llmdata:LlmCallParms,name:str,retry:int=3)->QueryResponse|None:
    '''
    Makes llm api request and handles the retry logic
    '''
    i=0
    delay =0
    while i <retry:
        try:
            await asyncio.sleep(delay)
            query_rsp :QueryResponse = await ask_llm(
                context=llmdata.context,
                sources=llmdata.sources,
                client=llmdata.client,
                query=llmdata.query,
                c_limit=llmdata.c_limit,
                t_limit=llmdata.t_limit
            )
            if query_rsp:
                print("Success")
                return query_rsp
        except HTTPException as e:
            if not should_retry(e):
                print("Retrying Stopped")
                break
            i+=1
            print(f"{name} | Retry {i},making request after {delay}s")
            delay +=2
    else:
        print(f"{name} failed, retry unsuccessful!")


def save_llmresponse():
    pass

async def main():
    pass