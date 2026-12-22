"""Run the workbench regression suite against a temporary, network-isolated store."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


def local_only(event, args):
    if event == 'socket.connect' and args[1][0] not in ('127.0.0.1', '::1'):
        raise PermissionError('External connections disabled for tests')
    if event == 'socket.getaddrinfo' and args[0] not in ('127.0.0.1','::1','localhost',None):
        raise PermissionError('External name resolution disabled for tests')


if __name__ == '__main__':
    os.chdir(Path(__file__).resolve().parent)
    sys.addaudithook(local_only)
    os.environ.update(DEEPSEEK_API_KEY='', PAPERAGENT_MILVUS_RANK_URL='',
                      LANGSMITH_TRACING='false', LANGCHAIN_TRACING_V2='false',
                      PYTHON_DOTENV_DISABLED='1')
    for name in ('PAPERAGENT_MAX_MODEL_CALLS','PAPERAGENT_REVIEW_MAX_CALLS',
                 'PAPERAGENT_REVIEW_MAX_TOKENS','PAPERAGENT_REVIEW_MAX_SECONDS'):
        os.environ.pop(name, None)
    with tempfile.TemporaryDirectory() as folder, patch('dotenv.load_dotenv', return_value=False):
        os.environ['PAPERAGENT_DATA'] = folder
        suite = unittest.defaultTestLoader.discover('backend/tests')
        result = unittest.TextTestRunner(verbosity=1).run(suite)
        sys.exit(0 if result.wasSuccessful() else 1)

