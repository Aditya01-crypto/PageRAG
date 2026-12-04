from pagerag.core.schemas import LLMMode, LLMProvider
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    AfterValidator,
    model_validator,
    field_validator
)
from typing import Annotated,TypeVar
from pathlib import Path

T= TypeVar("T")

def check_unique(items:list[T])->list[T]:
    if len(items)!= len(set(items)):
        seen =set()
        duplicates =[x for x in items if x in seen or seen.add(x)]
        raise ValueError(f"Duplicates not allowed: {duplicates}")
    return items

def check_not_blank(v:str)->str:
    if not v.strip():
        raise ValueError("String cannot be empty or whitespace only")
    return v.strip()

NonEmptyStr = Annotated[str,Field(min_length=1),AfterValidator(check_not_blank)]
UniqueNonEmptyList = Annotated[list[T],Field(min_length=1),AfterValidator(check_unique)]

class EvalConfig(BaseModel):
    model_config = ConfigDict(validate_assignment=True,extra="forbid")
    provider : LLMProvider
    judge_model:NonEmptyStr
    embedding_model:NonEmptyStr

class GenerationConfig(BaseModel):
    model_config = ConfigDict(validate_assignment=True,extra="forbid")
    top_k:int = Field(ge=5)
    fetch_k: int = Field(gt=0)
    token_limit:int = Field(default=2000,ge=500)

    @model_validator(mode="after")
    def validate_fetch_k(self)->"GenerationConfig":
        if self.fetch_k< self.top_k:
            raise ValueError(f"fetch_k {self.fetch_k} should be greater than or equal to top_k")
        return self


class ExperimentConfig(BaseModel):
    model_config = ConfigDict(validate_assignment=True,extra="forbid")
    provider :LLMProvider
    models :UniqueNonEmptyList[NonEmptyStr] 
    modes :UniqueNonEmptyList[LLMMode]
    evals_config :EvalConfig = Field(alias="eval")
    generation_config:GenerationConfig = Field(alias="gen")
    dataset : Path

    @field_validator("dataset")
    @classmethod
    def validate_dataset(cls,v:Path)->Path:
        if not v.exists():
            raise ValueError("dataset path doesn't exist")
        if not (v.is_file() and  v.suffix.lower()== ".json"):
            raise ValueError("provide path is not a json file")
        return v