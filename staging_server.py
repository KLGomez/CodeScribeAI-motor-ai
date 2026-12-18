from app.main import app
from app.core.github_client import RepositoryFilesResult
import app.services.analyzer as analyzer
import app.api.routes.analyze as routes
import uvicorn
from app.services.usage import current_usage, ModelCall

def files(url, token):
    from app.core.exceptions import RepoNotFoundException
    if url.endswith('/missing'):
        raise RepoNotFoundException()
    current_usage.get().commit = 'a'*40
    return RepositoryFilesResult(files={'main.py':'print(42)'}, files_analyzed=1, files_total=1, truncated=False)

async def generate(self, **kwargs):
    current_usage.get().calls.append(ModelCall(model='fixture',inputTokens=15,outputTokens=5,totalTokens=20,completed=True))
    return '## Prueba de lanzamiento', 20

analyzer.fetch_repository_files = files
analyzer.LLMService.generate_full_architecture_docs = generate
routes.public_revision = lambda url: 'a'*40
uvicorn.run(app,host='0.0.0.0',port=8000)
