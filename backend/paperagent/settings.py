from dataclasses import dataclass
from pathlib import Path
import os
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
if os.getenv('PAPERAGENT_DEMO_ONLY') != '1':
    load_dotenv(ROOT / '.env')
else:
    os.environ['DEEPSEEK_API_KEY'] = ''
    os.environ['PAPERAGENT_MILVUS_RANK_URL'] = ''
# Do not send project data to third-party tracing services implicitly.
os.environ['LANGSMITH_TRACING'] = 'false'
os.environ['LANGCHAIN_TRACING_V2'] = 'false'

@dataclass(frozen=True)
class Settings:
    data: Path = Path(os.getenv('PAPERAGENT_DATA', str(ROOT / 'data')))
    api_key: str = os.getenv('DEEPSEEK_API_KEY', '')
    base_url: str = os.getenv('DEEPSEEK_BASE_URL', 'https://api.deepseek.com')
    model: str = os.getenv('DEEPSEEK_MODEL', 'deepseek-flash')
    timeout: int = int(os.getenv('PAPERAGENT_MODEL_TIMEOUT', '90'))
    max_model_calls: int = int(os.getenv('PAPERAGENT_MAX_MODEL_CALLS', '12'))
    review_max_calls: int = int(os.getenv('PAPERAGENT_REVIEW_MAX_CALLS', '80'))
    review_max_tokens: int = int(os.getenv('PAPERAGENT_REVIEW_MAX_TOKENS', '200000'))
    review_max_seconds: int = int(os.getenv('PAPERAGENT_REVIEW_MAX_SECONDS', '1200'))
    task_token_limit: int | None = None
    max_active: int = int(os.getenv('PAPERAGENT_MAX_ACTIVE_RUNS', '2'))
    milvus_rank_url: str = os.getenv('PAPERAGENT_MILVUS_RANK_URL', '')
    milvus_policy: str = os.getenv('PAPERAGENT_MILVUS_POLICY', 'on_gap')

    @property
    def review_call_limit(self):
        if 'PAPERAGENT_MAX_MODEL_CALLS' in os.environ or self.max_model_calls != 12:
            return min(self.review_max_calls, self.max_model_calls)
        return self.review_max_calls

    def public(self):
        return {'provider':'DeepSeek','model':self.model,'configured':bool(self.api_key),
                'max_active':self.max_active,'version':'0.3.0',
                'evidence_scope':'abstracts and explicitly approved uploaded PDF excerpts'}
