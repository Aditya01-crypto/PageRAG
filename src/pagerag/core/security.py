import secrets
from fastapi import HTTPException,Security,status
from fastapi.security import APIKeyHeader
from pagerag.core.config import settings
import hashlib

api_key_headers = APIKeyHeader(name='X-API-Key',auto_error=False)

def _sha256(value:str)->bytes:
    return  hashlib.sha256(value.encode('utf-8')).digest()

def verify_api_keys(api_key:str|None = Security(api_key_headers))->str:
    expected_api_key = settings.PAGE_RAG_API_KEY.get_secret_value()

    if not secrets.compare_digest(_sha256(api_key or ""),_sha256(expected_api_key)):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key"
        )
    return api_key #type:ignore



