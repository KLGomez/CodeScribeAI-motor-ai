"""Pruebas unitarias de la integración LCEL con LangChain 1.x (M-11)."""

import os

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import FakeListChatModel, GenericFakeChatModel
from langchain_core.messages import AIMessage

from app.core.exceptions import AiUnavailableException, ServiceException
from app.services.llm_service import VERIFIED_GEMINI_MODELS, LLMService, ModuleSummarySchema


class FailingChatModel(BaseChatModel):
    """Modelo simulado que siempre falla para probar conmutación a fallbacks."""

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        raise RuntimeError("Primary model unavailable 503")

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        raise RuntimeError("Primary model unavailable 503")

    @property
    def _llm_type(self) -> str:
        return "failing_chat_model"


@pytest.mark.asyncio
async def test_lcel_direct_route_with_fake_chat_model():
    """Verifica la generación directa de documentación con modelo falso de LangChain."""
    expected_doc = (
        "# Documentación Técnica: demo-app\n\n"
        "## 1. Propósito General del Sistema\nSistema de demostración.\n\n"
        "## 2. Arquitectura y Flujo de Datos\nPatrón cliente-servidor.\n\n"
        "## 3. Stack Tecnológico y Dependencias\nPython 3.12.\n\n"
        "## 4. Mapa de Responsabilidades por Directorio\nDirectorio app/.\n\n"
        "## 5. Análisis de Módulos y Componentes de Negocio\n### `main`\nLógica principal.\n\n"
        "## 6. Guía de Puesta en Marcha y Entorno\npython app/main.py\n"
    )

    fake_llm = FakeListChatModel(responses=[expected_doc])
    service = LLMService(custom_llm=fake_llm)

    doc, tokens = await service.generate_full_architecture_docs(
        repo_url="https://github.com/test/demo-app",
        repo_name="demo-app",
        file_tree="app/main.py",
        manifest_content="requirements.txt",
        readme_content="Demo readme",
        source_code_bundle="print('hello')",
    )

    assert "## 1. Propósito General del Sistema" in doc
    assert "## 6. Guía de Puesta en Marcha y Entorno" in doc
    assert isinstance(tokens, int)


@pytest.mark.asyncio
async def test_lcel_usage_metadata_token_accumulation():
    """Verifica que los tokens reales de usage_metadata en AIMessage se extraigan y contabilicen (M-11.5)."""
    fake_msg = AIMessage(
        content="Documentación técnica simulada ## 1. Propósito",
        usage_metadata={"input_tokens": 120, "output_tokens": 80, "total_tokens": 200},
    )

    fake_llm = GenericFakeChatModel(messages=iter([fake_msg]))
    service = LLMService(custom_llm=fake_llm)

    doc, tokens = await service.generate_full_architecture_docs(
        repo_url="https://github.com/test/token-app",
        repo_name="token-app",
        file_tree="app/main.py",
        manifest_content="",
        readme_content="",
        source_code_bundle="code",
    )

    assert tokens == 200
    assert "## 1. Propósito" in doc


@pytest.mark.asyncio
async def test_lcel_map_reduce_group_summary_and_compose():
    """Verifica las cadenas de resumen grupal (MAP) y consolidación final (REDUCE) (M-11.3)."""
    fake_summary = "Resumen del módulo de autenticación con JWT."
    fake_final_doc = "# Documentación Final Consolidada\n## 1. Propósito\nSistema integrado."

    fake_llm = FakeListChatModel(responses=[fake_summary, fake_final_doc])
    service = LLMService(custom_llm=fake_llm)

    # 1. Fase MAP
    summary, tokens_map = await service.summarize_group(
        group_name="auth",
        repo_name="my-app",
        group_files_bundle="auth_service.py content",
    )
    assert "autenticación con JWT" in summary

    # 2. Fase REDUCE
    composed_doc, tokens_reduce = await service.compose_from_summaries(
        repo_url="https://github.com/test/my-app",
        repo_name="my-app",
        file_tree="auth/\nmain.py",
        manifest_content="",
        readme_content="",
        modules_summaries=f"### auth\n{summary}",
    )
    assert "Documentación Final Consolidada" in composed_doc


@pytest.mark.asyncio
async def test_lcel_model_fallback_on_primary_failure():
    """Verifica que el mecanismo .with_fallbacks pase al siguiente modelo ante fallo (M-6, M-11.2)."""
    failing_primary = FailingChatModel()
    successful_fallback = FakeListChatModel(responses=["Documento generado por modelo secundario"])

    fallback_chain = failing_primary.with_fallbacks([successful_fallback])
    service = LLMService(custom_llm=fallback_chain)

    doc, _tokens = await service.generate_full_architecture_docs(
        repo_url="https://github.com/test/fallback-app",
        repo_name="fallback-app",
        file_tree="",
        manifest_content="",
        readme_content="",
        source_code_bundle="",
    )

    assert "modelo secundario" in doc


@pytest.mark.asyncio
async def test_lcel_structured_output_module_schema():
    """Verifica que el schema Pydantic estructurado sea compatible y válido (M-11.4)."""
    schema = ModuleSummarySchema(
        module_name="auth.service",
        purpose="Autenticación segura de usuarios mediante JWT",
        inputs_outputs="Recibe credenciales, devuelve tokens firmados",
        dependencies=["users.service", "crypto.util"],
    )

    assert schema.module_name == "auth.service"
    assert "crypto.util" in schema.dependencies


@pytest.mark.asyncio
async def test_lcel_extracts_clean_text_from_list_content_with_signatures():
    """Verifica que el contenido devuelto como lista con extras y firmas de Gemini se extraiga como texto plano limpio."""
    list_content = [
        {
            "type": "text",
            "text": "# Documentación Limpia\n\n## 1. Propósito General del Sistema\nDetalles del sistema.",
            "extras": {"signature": "abc123xyz"},
        }
    ]
    fake_msg = AIMessage(
        content=list_content,
        usage_metadata={"input_tokens": 100, "output_tokens": 50, "total_tokens": 150},
    )
    fake_llm = GenericFakeChatModel(messages=iter([fake_msg]))
    service = LLMService(custom_llm=fake_llm)

    doc, tokens = await service.generate_full_architecture_docs(
        repo_url="https://github.com/test/clean-app",
        repo_name="clean-app",
        file_tree="src/App.tsx",
        manifest_content="",
        readme_content="",
        source_code_bundle="",
    )

    assert tokens == 150
    assert not doc.startswith("[{")
    assert "signature" not in doc
    assert "## 1. Propósito General del Sistema" in doc
    assert "Detalles del sistema." in doc


def test_no_deprecated_langchain_prompts_imported():
    """Asegura que no exista ningún import obsoleto de 'langchain.prompts' en la aplicación (M-11)."""
    app_dir = os.path.join(os.path.dirname(__file__), "..", "app")
    for root, _, files in os.walk(app_dir):
        for f in files:
            if f.endswith(".py"):
                path = os.path.join(root, f)
                with open(path, "r", encoding="utf-8") as file_obj:
                    content = file_obj.read()
                    assert "from langchain.prompts" not in content, f"Import obsoleto en {path}"
                    assert "import langchain.prompts" not in content, f"Import obsoleto en {path}"


def test_verified_gemini_models_updated():
    assert VERIFIED_GEMINI_MODELS == [
        "gemini-3.8-flash",
        "gemini-3.6-flash",
        "gemini-3.5-flash-lite",
    ]


class CountingErrorChatModel(BaseChatModel):
    """Modelo simulado que cuenta invocaciones y lanza un error configurable."""

    exc_factory: object

    def __init__(self, exc_factory):
        super().__init__(exc_factory=exc_factory)
        self._calls = 0

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self._calls += 1
        raise self.exc_factory()

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        self._calls += 1
        raise self.exc_factory()

    @property
    def _llm_type(self) -> str:
        return "counting_error_chat_model"


class _FakeHttpError(Exception):
    def __init__(self, message: str, status_code: int):
        super().__init__(message)
        self.status_code = status_code


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "exc_factory,expected_status",
    [
        (lambda: _FakeHttpError("InvalidArgument: bad request", 400), 400),
        (lambda: _FakeHttpError("Unauthenticated", 401), 401),
        (lambda: _FakeHttpError("PermissionDenied", 403), 403),
        (lambda: _FakeHttpError("NotFound: unknown model", 404), 404),
        (lambda: _FakeHttpError("Unprocessable entity", 422), 422),
    ],
)
async def test_no_retry_and_no_cascade_on_4xx_terminal_errors(exc_factory, expected_status):
    primary = CountingErrorChatModel(exc_factory=exc_factory)
    fallback = CountingErrorChatModel(exc_factory=lambda: RuntimeError("fallback should not be called"))

    service = LLMService(custom_llm=primary)
    service._model_candidates = [primary, fallback]
    service.custom_llm = None

    with pytest.raises(ServiceException) as exc_info:
        await service.generate_full_architecture_docs(
            repo_url="https://github.com/test/app",
            repo_name="app",
            file_tree="app/main.py",
            manifest_content="",
            readme_content="",
            source_code_bundle="print(1)",
        )

    assert not isinstance(exc_info.value, AiUnavailableException)
    assert exc_info.value.status_code == expected_status
    assert primary._calls == 1
    assert fallback._calls == 0


@pytest.mark.asyncio
async def test_transient_error_retries_max_2_attempts_then_falls_back():
    primary = CountingErrorChatModel(exc_factory=lambda: _FakeHttpError("ServiceUnavailable 503", 503))
    fallback = FakeListChatModel(responses=["Documento generado por fallback"])

    service = LLMService(custom_llm=primary)
    service._model_candidates = [primary, fallback]
    service.custom_llm = None

    doc, _ = await service.generate_full_architecture_docs(
        repo_url="https://github.com/test/app",
        repo_name="app",
        file_tree="app/main.py",
        manifest_content="",
        readme_content="",
        source_code_bundle="print(1)",
    )

    assert primary._calls == 2
    assert "Documento generado por fallback" in doc


def test_observability_langsmith_flags(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    from app.config import get_settings

    get_settings.cache_clear()
    LLMService(custom_llm=FakeListChatModel(responses=["ok"]))
    assert os.environ.get("LANGSMITH_TRACING") == "false"
    assert os.environ.get("LANGCHAIN_TRACING_V2") == "false"

    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "ls_test_key_123")
    get_settings.cache_clear()
    LLMService(custom_llm=FakeListChatModel(responses=["ok"]))
    assert os.environ.get("LANGSMITH_TRACING") == "true"
    assert os.environ.get("LANGSMITH_HIDE_INPUTS") == "true"
    assert os.environ.get("LANGSMITH_HIDE_OUTPUTS") == "true"


def test_build_llm_passes_thinking_level_for_supported_models(monkeypatch):
    from langchain_google_genai import ChatGoogleGenerativeAI

    from app.config import get_settings

    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.setenv("GEMINI_API_KEY", "test_gemini_api_key_123456")
    monkeypatch.delenv("GEMINI_THINKING_LEVEL", raising=False)
    get_settings.cache_clear()

    service = LLMService(custom_llm=FakeListChatModel(responses=["ok"]))
    assert service.settings.gemini_thinking_level == "low"

    llm_38 = service._build_llm("gemini-3.8-flash")
    assert isinstance(llm_38, ChatGoogleGenerativeAI)
    assert llm_38.thinking_level == "low"

    llm_36 = service._build_llm("gemini-3.6-flash")
    assert isinstance(llm_36, ChatGoogleGenerativeAI)
    assert llm_36.thinking_level == "low"

    llm_35 = service._build_llm("gemini-3.5-flash-lite")
    assert isinstance(llm_35, ChatGoogleGenerativeAI)
    assert llm_35.thinking_level is None


def test_build_llm_respects_custom_thinking_level(monkeypatch):
    from app.config import get_settings

    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.setenv("GEMINI_API_KEY", "test_gemini_api_key_123456")
    monkeypatch.setenv("GEMINI_THINKING_LEVEL", "medium")
    get_settings.cache_clear()

    service = LLMService(custom_llm=FakeListChatModel(responses=["ok"]))
    llm_38 = service._build_llm("gemini-3.8-flash")
    assert llm_38.thinking_level == "medium"

    get_settings.cache_clear()


@pytest.mark.asyncio
async def test_503_without_fallback_reports_exhaustion(caplog):
    from unittest.mock import patch

    model = CountingErrorChatModel(exc_factory=lambda: _FakeHttpError("ServiceUnavailable", 503))
    service = LLMService(custom_llm=model)
    with patch("app.services.llm_service.asyncio.sleep") as sleep:
        with pytest.raises(AiUnavailableException, match="temporalmente"):
            await service.generate_full_architecture_docs(
                "https://github.com/example/demo", "demo", "app.py", "", "", "print(1)"
            )
    sleep.assert_awaited_once_with(1.0)
    assert model._calls == 2
    assert "candidato 1 de 1" in caplog.text
