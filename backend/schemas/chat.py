from pydantic import BaseModel, Field 
from typing import Optional 

class ChatRequest(BaseModel): 
    question : str = Field(min_length=1 , max_length=10000)
    thread_id : str 

class TitleRequest(BaseModel):
    title : str = Field(min_length=1, max_length=100)

class ChatValidationResponse(BaseModel): 
    question : str 
    thread_id : str 
    pii_detected : list[str]