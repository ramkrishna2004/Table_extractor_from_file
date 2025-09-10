from typing import List, Optional
from pydantic import BaseModel


class Table(BaseModel):
    table_id: int
    source_page: Optional[int] = None
    headers: List[str]
    rows: List[List[str]]


class ExtractionResult(BaseModel):
    extracted_tables: List[Table]
    message: Optional[str] = None


