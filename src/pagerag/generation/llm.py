from openai import AsyncOpenAI, AsyncStream, APIConnectionError,APIStatusError
from openai.types.chat import ChatCompletionMessageParam,ChatCompletionChunk
from fastapi import HTTPException
import json
from typing import AsyncGenerator
from pagerag.core.schemas import QueryResponse,QueryRequest

system_prompt ='''You are a helpful assistant. Answer the question based ONLY on the context provided below.
    If the context does not contain enough information to answer the question, say "I don't have enough information in the provided documents to answer this."
    Do not use any prior knowledge outside of the context.'''

def initialize_user_prompt(context,question):
    prompt_template = f"""
    Question: {question}
    Context: {" ".join(context)}
    Answer:"""

    return prompt_template


async def ask_llm(context,sources,llmclient:AsyncOpenAI,query:str,model:str,token_limit:int=2000):
    user_prompt = initialize_user_prompt(context=context,question=query)
    user_message ={"role":"user","content":user_prompt}
    messages :list[ChatCompletionMessageParam]= [
    {"role":"system",
     "content":system_prompt
    },
    ]
    messages.append(user_message)# type: ignore
    try:
        response =await llmclient.chat.completions.create(
            model=model,messages=messages,max_tokens=token_limit
        )

    except APIStatusError as exc:
        raise HTTPException(status_code=exc.status_code,detail=exc.message)
    except APIConnectionError as exc:
        raise HTTPException(status_code=503,detail="Failed to connect to LLM provider")
    # if raw_response.status_code !=200:
    #     raise HTTPException(status_code=raw_response.status_code,detail=f"{raw_response.text}")
    
    # response = raw_response.parse()
    llm_response = response.choices[0].message.content or ""

    return QueryResponse(answer=llm_response,sources=sources,question=query,context=context)
    
async def event_generator(stream:AsyncStream[ChatCompletionChunk],sources:list)->AsyncGenerator[str,None]:
    try:
        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content is not None: 
                content = chunk.choices[0].delta.content
                if content:
                    yield f"data: {json.dumps({'text':content})}\n\n"

        yield f"data: {json.dumps({'sources':sources})}\n\n"
        yield f"data: [DONE]\n\n"
    except Exception as e:
        yield f"data: {json.dumps({'error':str(e)})}\n\n"

async def ask_llm_stream(context,sources,llmclient:AsyncOpenAI,query:str,model:str,token_limit:int=2000):
    user_prompt = initialize_user_prompt(context=context,question=query)
    user_message ={"role":"user","content":user_prompt}
    messages :list[ChatCompletionMessageParam]= [
    {"role":"system",
     "content":system_prompt
    },
    ]
    messages.append(user_message)# type: ignore
    try:
        response = await llmclient.chat.completions.create(
         model=model,messages=messages,max_tokens=token_limit,stream=True
    )
    except APIStatusError as exc:
        raise HTTPException(status_code=exc.status_code,detail=exc.message)

    except APIConnectionError as exc:
        raise HTTPException(503,detail="Failed to connect to the LLM provider")

    # if raw_response.status_code != 200:
    #     raise HTTPException(raw_response.status_code,detail=raw_response.text)

    event = response 
    return event_generator(event,sources)

