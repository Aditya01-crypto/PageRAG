'''Gets llm / PageRAG response for each quesiton + model+ mode  '''

from pagerag.core.resources import AppResources
from dataclasses import dataclass
from pagerag.service.rag import execute_query
from pagerag.core.schemas import QueryRequest,QueryResponse
import time


class RAGAdapter:

    def __init__(self,resource:AppResources) -> None:
        self.resource = resource

    async def generate(self,query_config:QueryRequest)-> tuple[QueryResponse,float]:
        llmclients = self.resource.llm_clients
        collection = self.resource.collection
        bm25 = self.resource.bm25
        start = time.perf_counter()
        llm_response = await execute_query(query_config,llmclients,collection,bm25)
        latency = time.perf_counter() - start
        return llm_response , latency