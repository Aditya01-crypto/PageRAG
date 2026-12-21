'''
Provides utility function for chunking text data
'''
from pagerag.core.schemas import DocumentResult,Chunk
from datetime import datetime
from typing import Literal,TypeAlias
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
from functools import wraps

ChunkStrategy :TypeAlias = Literal["word_based","model_aware_recursive"]

def require_strategy(expected:ChunkStrategy):
    def decorator(func):
        @wraps(func)
        def wrapper(self,*args,**kwargs):
            if self.strategy != expected:
                raise ValueError(f"{func.__name__} is not allowed when strategy = {self.strategy}.\nExpected strategy='{expected}'")
            return func(*args,**kwargs)
        return wrapper
    return decorator

class Chunker:
    def __init__(self,strategy:ChunkStrategy) -> None:
        self.strategy= strategy

    @require_strategy('word_based')
    def word_based_chunk(self,text:str,chunk_size:int,overlap_size:int):
        self.chunk_size= chunk_size
        self.overlap_size = overlap_size

        if self.chunk_size <= 0:
            raise ValueError("Chunk size must be positive")
        if self.overlap_size < 0:
            raise ValueError("Overlap must be non-negative")
        if self.overlap_size >= self.chunk_size:
            raise ValueError("Overlap must be less than chunk size")
        words = text.split()
        if not words:
            return 

        step = self.chunk_size - self.overlap_size
        emitted = False
        for start in range(0,len(words),step):
            window = words[start:start+self.chunk_size]
            if emitted and len(window)<= self.chunk_size:
                break
            yield window
            emitted = True
            if start + self.chunk_size >= len(words):
                break

    @require_strategy("model_aware_recursive") 
    def model_aware_recursive_chunk(self,text:str,model:SentenceTransformer,headroom_tokens:int=30,overlap_ratio:float=0.15):
        if model is None:
            raise ValueError("model parameter is required for model aware recursive")
        if not(0.0<= overlap_ratio<=1.0):
            raise ValueError("overlap_ratio must be between 0.0 and 1.0 (exclusive) ")

        max_tokens = getattr(model,"max_seq_length",256)
        self.chunk_size = max(64,(max_tokens-headroom_tokens))
        self.overlap_size  = int( self.chunk_size * overlap_ratio)

        self.splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
            tokenizer=model.tokenizer,
            chunk_size=self.chunk_size,
            chunk_overlap = self.overlap_size, 
        ) 
        return self.splitter.split_text(text)
            



    def get_count(self,chunk:list[str]):
        ''' A utility function that returns word_count:char_count for 
            given chunk'''
        
        word_count=len(chunk)
        char_count=len("".join(chunk))

        return (word_count,char_count)

    def build_document_result(filename:str,file_type:str,text,chunk_size,overlap)->DocumentResult:
        if text and  isinstance(text,str):
            chunks_generator=chunk_text(text,chunk_size,overlap)
            total_char_count,total_word_count=0,0
            chunks,now=[],datetime.now()

            for idx, chunk in enumerate(chunks_generator):
                word_count,char_count=get_count(chunk)

                total_char_count+=char_count
                total_word_count+=word_count
                chunk_obj=Chunk(chunk_id=f"{filename}_chunk_{idx}",text=chunk,word_count=word_count,char_count=char_count)

                chunks.append(chunk_obj)
                

            return DocumentResult(filename=filename,file_type=file_type,total_chars=total_char_count,total_words=total_word_count,chunks=chunks,processed_at=now)
        else:
            now=datetime.now()
            return DocumentResult(filename=filename,file_type=file_type,total_chars=0,total_words=0,chunks=[],processed_at=now,error=f"Couldn't extract content from {filename},Reason: {str(text)}")
