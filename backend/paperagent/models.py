from typing import Literal
from pydantic import BaseModel, Field, ConfigDict

class RunInput(BaseModel):
    model_config = ConfigDict(extra='forbid')
    topic: str = Field(min_length=3,max_length=400)
    mode: Literal['demo','deepseek','slr','paper','review'] = 'demo'
    max_papers: int = Field(default=6,ge=2,le=20)
    sources: list[Literal['arxiv','crossref']] = Field(default_factory=lambda:['arxiv','crossref'],min_length=1,max_length=2)
    document_ids: list[str] = Field(default_factory=list,max_length=4)
    allow_full_text: bool = False
    rq_count: int = Field(default=3, ge=1, le=6)
    library_first: bool = False
    agentic_search: bool = False
    hybrid_search: bool = False
    verify_evidence: bool = False
    advanced_review: bool = False
    offline_review: bool = False
    runtime: Literal["langgraph","lite"] = "langgraph"

class ContinueReview(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    questions: list[str] = Field(min_length=1, max_length=10)
    query: str | None = Field(default=None, max_length=180)
    since_year: int | None = Field(default=None, ge=1900, le=2100)
    refresh: list[str] = Field(default_factory=list, max_length=10)

class ReviewConfirmation(BaseModel):
    questions: list[str] = Field(min_length=1,max_length=10)

class LibraryAction(BaseModel):
    query: str | None = Field(default=None, max_length=180)

class QuestionPolish(BaseModel):
    question: str = Field(min_length=5, max_length=250)

class Paper(BaseModel):
    id: str = ''
    title: str
    authors: list[str] = []
    year: int | None = None
    abstract: str = ''
    doi: str | None = None
    arxiv_id: str | None = None
    url: str = ''
    source: str = ''
    sources: list[str] = []
    source_records: list[dict] = []
    verification: str = 'source_metadata'
    publication_type: str = 'unknown'
    conflicts: list[str] = []

class SearchArgs(BaseModel):
    model_config = ConfigDict(extra='forbid')
    query: str = Field(min_length=3,max_length=250)
    sources: list[Literal['arxiv','crossref']] = Field(min_length=1,max_length=2)

class ReadingCard(BaseModel):
    model_config = ConfigDict(extra='forbid')
    paper_id: str
    key_points: list[str] = Field(max_length=5)
    limitations: list[str] = Field(max_length=4)
    evidence_ids: list[str] = Field(min_length=1,max_length=5)

class ReadingOutput(BaseModel):
    cards: list[ReadingCard]

class Critique(BaseModel):
    needs_revision: bool
    issues: list[str] = Field(max_length=12)

SEARCH_TOOL = {'type':'function','function':{
    'name':'search_papers','description':'Search scholarly metadata and abstracts. Returns actual source records; no full-text claims.',
    'parameters':{'type':'object','properties':{'query':{'type':'string'},
                  'sources':{'type':'array','items':{'type':'string','enum':['arxiv','crossref']}}},
                  'required':['query','sources'],'additionalProperties':False}}}

