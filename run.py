"""Run the built React application and FastAPI from one local process."""
import sys,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent/'backend'))
if __name__=='__main__':
    import uvicorn
    from paperagent.settings import Settings  # Loads the local .env before selecting the port.
    # Deliberately local-only. Public deployment requires authentication first.
    uvicorn.run('paperagent.main:app',host='127.0.0.1',port=int(os.getenv('PAPERAGENT_PORT','17865')),workers=1)
