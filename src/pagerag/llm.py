from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionMessageParam
from fastapi import HTTPException
import json
from pagerag.schemas import QueryResponse,QueryRequest

system_prompt ='''You are a helpful assistant. Answer the question based ONLY on the context provided below.
    If the context does not contain enough information to answer the question, say "I don't have enough information in the provided documents to answer this."
    Do not use any prior knowledge outside of the context.'''

def initialize_user_prompt(context,question):
    prompt_template = f"""
    Question: {question}
    Context: {" ".join(context)}
    Answer:"""

    return prompt_template


messages :list[ChatCompletionMessageParam]= [
    {"role":"system",
     "content":system_prompt
    },
]


async def ask_llm(context,sources,llmclient:AsyncOpenAI,query:str,model:str,token_limit:int=2000):
    user_prompt = initialize_user_prompt(context=context,question=query)
    user_message ={"role":"user","content":user_prompt}
    messages.append(user_message)# type: ignore
    response =await llmclient.chat.completions.with_raw_response.create(
        model=model,messages=messages
    )
    if response.status_code ==200:
        completion = response.parse()
        llm_response = completion.choices[0].message.content or ""
  
        return QueryResponse(answer=llm_response,sources=sources,question=query,context=context)
    else:
        raise HTTPException(status_code=response.status_code,detail=f"{response.text}")

# async def event_generator(context,sources,llmclient:AsyncOpenAI,query:str,token_limit:int=2000):
#     accumulated_text=""
#     prompt=initialize_user_prompt(context,query)
   
#     async with client.stream("POST",STREAM_URL,headers=headers,json=payload)as response:
#         response.raise_for_status()
#         async for line in response.aiter_lines():
#             if line.startswith("data: "):
#                 raw_data =  line[6:].strip()
#                 if not raw_data or raw_data == '[DONE]':
#                     continue

#                 try:
#                     data=json.loads(raw_data)

#                     chunk_text=extract_gemini_response(data)

#                     if chunk_text:
#                         accumulated_text+=chunk_text
#                         yield f"data: {json.dumps({'chunk':chunk_text})}\n\n"

#                 except json.JSONDecodeError:
#                     continue
#     response_payload= QueryResponse(answer=accumulated_text,sources=sources,question=query)
#     yield f"data: {response_payload.model_dump_json(exclude_none=True)}\n\n" # exclude_none=True to avoid showing context None for stream endpoint