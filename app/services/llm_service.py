"""Servicio de integración con LLM usando LangChain 1.x (LCEL) y ChatGoogleGenerativeAI (M-11)."""

import asyncio
import logging
import os
import re
from typing import Any, List, Optional, Tuple

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

from app.config import get_settings
from app.core.exceptions import AiTimeoutException, AiUnavailableException, ServiceException
from app.prompts.architecture_prompts import (
    CORRECTION_PROMPT_TEMPLATE,
    DOCUMENTATION_PROMPT_TEMPLATE,
    GROUP_SUMMARY_PROMPT_TEMPLATE,
    MAP_REDUCE_COMPOSE_PROMPT_TEMPLATE,
    wrap_untrusted_repo_file,
)
from app.services.usage import invoke_measured
from app.utils.sanitizer import sanitize_llm_markdown

logger = logging.getLogger(__name__)
TRANSIENT_RETRY_DELAY_SECONDS = 1.0

VERIFIED_GEMINI_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
]

_TERMINAL_4XX_CODE_MAP = {
    400: ("AI_BAD_REQUEST", "Solicitud inválida rechazada por el proveedor de IA (400)."),
    422: ("AI_UNPROCESSABLE", "Contenido no procesable por el proveedor de IA (422)."),
    401: ("AI_AUTH_ERROR", "Credenciales de IA inválidas o no autenticadas (401)."),
    403: ("AI_PERMISSION_DENIED", "Permisos insuficientes para acceder al modelo de IA (403)."),
    404: ("AI_MODEL_NOT_FOUND", "El modelo de IA solicitado no fue encontrado (404)."),
}
_TERMINAL_4XX_NAME_TO_STATUS = {
    "invalidargument": 400,
    "badrequesterror": 400,
    "unprocessableentity": 422,
    "unauthenticated": 401,
    "authenticationerror": 401,
    "permissiondenied": 403,
    "notfound": 404,
}
_TERMINAL_4XX_REGEX = re.compile(
    r"\b(400|401|403|404|422)\b|invalid[_\s]?argument|permission[_\s]?denied|unauthenticated|not[_\s]?found",
    re.IGNORECASE,
)
_TRANSIENT_ERROR_NAMES = {
    "resourceexhausted",
    "serviceunavailable",
    "internalservererror",
    "toomanyrequests",
    "deadlineexceeded",
    "apiconnectionerror",
    "servererror",
}
_TRANSIENT_ERROR_REGEX = re.compile(
    r"\b(429|500|503|504)\b|resource[_\s]?exhausted|service[_\s]?unavailable|rate\s*limit|too\s*many\s*requests|timeout|timed\s*out|connection\s*(reset|aborted|refused|error)|temporarily\s*unavailable",
    re.IGNORECASE,
)


class ModuleSummarySchema(BaseModel):
    """Esquema estructurado para análisis de módulo o componente (M-11.4)."""

    module_name: str = Field(description="Nombre identificador del módulo o archivo analizado")
    purpose: str = Field(description="Responsabilidad técnica y propósito en el sistema")
    inputs_outputs: str = Field(description="Entradas (props, parámetros) y salidas (retornos, eventos)")
    dependencies: List[str] = Field(default_factory=list, description="Lista de módulos o dependencias consumidas")


class LLMService:
    """Gestiona la cadena LCEL y comunicación con Google Gemini usando LangChain 1.x."""

    def __init__(self, custom_llm: Optional[BaseChatModel] = None):
        self.settings = get_settings()
        self.custom_llm = custom_llm
        self._model_candidates: List[BaseChatModel] = []
        self._init_observability()
        self.chain = self._build_main_chain()

    def _init_observability(self) -> None:
        """Configura opcionalmente trazas con LangSmith si está habilitado sin filtrar código de usuarios."""
        is_prod = (self.settings.environment or "").strip().lower() == "production"
        explicit_tracing = (
            "langsmith_tracing" in self.settings.model_fields_set and self.settings.langsmith_tracing
        )
        should_enable = bool(
            self.settings.langsmith_tracing
            and self.settings.langsmith_api_key
            and (not is_prod or explicit_tracing)
        )
        if should_enable:
            os.environ["LANGSMITH_TRACING"] = "true"
            os.environ["LANGSMITH_API_KEY"] = self.settings.langsmith_api_key
            os.environ["LANGSMITH_HIDE_INPUTS"] = "true"
            os.environ["LANGSMITH_HIDE_OUTPUTS"] = "true"
            logger.info("Observabilidad con LangSmith activada mediante variables de entorno (inputs/outputs ocultos)")
        else:
            os.environ["LANGSMITH_TRACING"] = "false"
            os.environ["LANGCHAIN_TRACING_V2"] = "false"

    @staticmethod
    def _supports_thinking_level(model_name: str) -> bool:
        """Indica si el modelo Gemini soporta el parámetro thinking_level (3.8/3.6)."""
        normalized = (model_name or "").strip().lower()
        return "gemini-3.8" in normalized or "gemini-3.6" in normalized

    def _build_llm(self, model_name: str) -> BaseChatModel:
        """Construye una instancia de ChatGoogleGenerativeAI con timeout explícito y sin reintentos internos (M-6)."""
        api_key = self.settings.gemini_api_key or os.getenv("GOOGLE_API_KEY", "")
        if not api_key:
            raise AiUnavailableException(
                "La clave de Google Gemini (GEMINI_API_KEY / GOOGLE_API_KEY) no está configurada."
            )

        kwargs: dict[str, Any] = {
            "model": model_name,
            "google_api_key": api_key,
            "timeout": float(self.settings.gemini_timeout_seconds),
            "max_retries": 0,
            "max_output_tokens": self.settings.gemini_max_output_tokens,
        }
        if model_name not in {"gemini-3.6-flash", "gemini-3.5-flash-lite"}:
            kwargs["temperature"] = 0.1
        if self._supports_thinking_level(model_name):
            kwargs["thinking_level"] = self.settings.gemini_thinking_level

        return ChatGoogleGenerativeAI(**kwargs)

    def _build_main_chain(self) -> Any:
        """Construye la cadena principal y candidatos de fallback desde configuración (M-6, M-11.2)."""
        if self.custom_llm is not None:
            self._model_candidates = [self.custom_llm]
            return self.custom_llm

        primary_model, *fallback_models = self.settings.gemini_candidates

        try:
            primary_llm = self._build_llm(primary_model)
            fallback_llms = [self._build_llm(m) for m in fallback_models]
            self._model_candidates = [primary_llm, *fallback_llms]

            if fallback_llms:
                return primary_llm.with_fallbacks(fallback_llms)
            return primary_llm
        except Exception as exc:
            logger.warning(f"No se pudo inicializar ChatGoogleGenerativeAI en constructor: {type(exc).__name__}")
            self._model_candidates = []
            return None

    @staticmethod
    def _iter_exception_chain(exc: BaseException):
        current: Optional[BaseException] = exc
        seen = set()
        while current is not None and id(current) not in seen:
            seen.add(id(current))
            yield current
            current = current.__cause__ or current.__context__

    @classmethod
    def _classify_terminal_4xx(cls, exc: BaseException) -> Optional[ServiceException]:
        """Clasifica errores 4xx terminales en ServiceException sin reintentos ni cascada."""
        if isinstance(exc, ServiceException) and not isinstance(exc, (AiTimeoutException, AiUnavailableException)):
            return exc

        for err in cls._iter_exception_chain(exc):
            for attr in ("status_code", "code", "status"):
                val = getattr(err, attr, None)
                if isinstance(val, int) and val in _TERMINAL_4XX_CODE_MAP:
                    code, msg = _TERMINAL_4XX_CODE_MAP[val]
                    return ServiceException(code=code, message=msg, status_code=val)

            cls_name = type(err).__name__.lower()
            if cls_name in _TERMINAL_4XX_NAME_TO_STATUS:
                status_val = _TERMINAL_4XX_NAME_TO_STATUS[cls_name]
                code, msg = _TERMINAL_4XX_CODE_MAP[status_val]
                return ServiceException(code=code, message=msg, status_code=status_val)

            match = _TERMINAL_4XX_REGEX.search(str(err))
            if match:
                token = match.group(0).lower().replace(" ", "").replace("_", "")
                if token.isdigit() and int(token) in _TERMINAL_4XX_CODE_MAP:
                    status_val = int(token)
                else:
                    status_val = _TERMINAL_4XX_NAME_TO_STATUS.get(token, 400)
                code, msg = _TERMINAL_4XX_CODE_MAP[status_val]
                return ServiceException(code=code, message=msg, status_code=status_val)

        return None

    @classmethod
    def _is_transient_error(cls, exc: BaseException) -> bool:
        """Determina si una excepción corresponde a un error transitorio reintentable."""
        if cls._classify_terminal_4xx(exc) is not None:
            return False

        for err in cls._iter_exception_chain(exc):
            if isinstance(err, (TimeoutError, asyncio.TimeoutError, ConnectionError, AiTimeoutException, AiUnavailableException)):
                return True
            for attr in ("status_code", "code", "status"):
                val = getattr(err, attr, None)
                if isinstance(val, int) and val in (429, 500, 503, 504):
                    return True
            if type(err).__name__.lower() in _TRANSIENT_ERROR_NAMES:
                return True
            if _TRANSIENT_ERROR_REGEX.search(str(err)):
                return True

        return False

    @classmethod
    def _is_timeout_error(cls, exc: BaseException) -> bool:
        for err in cls._iter_exception_chain(exc):
            if isinstance(err, (TimeoutError, asyncio.TimeoutError, AiTimeoutException)):
                return True
            if "timeout" in str(err).lower() or "timed out" in str(err).lower():
                return True
        return False

    async def _invoke_with_transient_retry(
        self,
        prompt_template: Any,
        inputs: dict,
        model: BaseChatModel,
        max_attempts: int = 2,
    ) -> Any:
        """Invoca el runnable con un máximo de 2 intentos totales únicamente ante errores transitorios."""
        chain = prompt_template | model
        last_exc: Optional[Exception] = None

        for attempt in range(1, max_attempts + 1):
            try:
                return await invoke_measured(chain, inputs, model)
            except Exception as exc:
                terminal = self._classify_terminal_4xx(exc)
                if terminal is not None:
                    raise terminal from exc

                last_exc = exc
                if attempt < max_attempts and self._is_transient_error(exc):
                    logger.warning(
                        f"Error transitorio en llamada LLM ({type(exc).__name__}), "
                        f"reintento {attempt}/{max_attempts - 1}"
                    )
                    await asyncio.sleep(TRANSIENT_RETRY_DELAY_SECONDS * attempt)
                    continue
                raise

        if last_exc is not None:
            raise last_exc

    def get_llm(self) -> BaseChatModel:
        """Devuelve el modelo configurado o genera una excepción tipificada si no está disponible."""
        if self.custom_llm is not None:
            return self.custom_llm
        if self.chain is None:
            self.chain = self._build_main_chain()
        if self.chain is None:
            raise AiUnavailableException(
                "El cliente de Google Gemini no está inicializado. Verifica GEMINI_API_KEY o GOOGLE_API_KEY."
            )
        return self.chain

    def build_runnable_chain(
        self, prompt_template: Any, llm: Optional[BaseChatModel] = None
    ) -> Any:
        """Cadena estándar LCEL: prompt | llm | StrOutputParser() (M-11.2)."""
        model = llm or self.get_llm()
        return prompt_template | model | StrOutputParser()

    @staticmethod
    def _extract_text_from_ai_message(content: Any) -> str:
        """Extrae de forma limpia el texto de AIMessage.content, incluso si viene en bloques/listas o dicts con extras."""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and "text" in item:
                    parts.append(str(item["text"]))
                elif hasattr(item, "text"):
                    parts.append(str(getattr(item, "text")))
            return "".join(parts)
        return str(content)

    @staticmethod
    def _unwrap_raw_content_string(text: str) -> str:
        """Si por algún motivo el contenido viene como string de lista python '[{\'type\': \'text\'...', lo desenvuelve."""
        s = text.strip()
        if (s.startswith("[{'type':") or s.startswith('[{"type":')) and ("'text':" in s or '"text":' in s):
            try:
                import ast
                parsed = ast.literal_eval(s)
                if isinstance(parsed, list):
                    parts = [p.get("text", "") for p in parsed if isinstance(p, dict) and "text" in p]
                    if parts:
                        return "".join(parts)
            except Exception:
                pass
        return text

    async def _invoke_chain_with_tokens(
        self,
        prompt_template: Any,
        inputs: dict,
        llm: Optional[BaseChatModel] = None,
    ) -> Tuple[str, int]:
        """Invoca un Runnable LCEL interceptando el AIMessage para extraer tokens reales de usage_metadata (M-11.5)."""
        if llm is not None:
            candidates = [llm]
        elif self.custom_llm is not None:
            candidates = [self.custom_llm]
        else:
            if not self._model_candidates:
                self.chain = self._build_main_chain()
            if not self._model_candidates:
                raise AiUnavailableException(
                    "El cliente de Google Gemini no está inicializado. Verifica GEMINI_API_KEY o GOOGLE_API_KEY."
                )
            candidates = self._model_candidates

        last_exc: Optional[Exception] = None
        response: Any = None

        for idx, candidate_model in enumerate(candidates):
            try:
                response = await self._invoke_with_transient_retry(
                    prompt_template, inputs, candidate_model, max_attempts=2
                )
                last_exc = None
                break
            except ServiceException as se:
                if not isinstance(se, (AiTimeoutException, AiUnavailableException)):
                    raise
                last_exc = se
                if idx < len(candidates) - 1:
                    logger.warning(f"Fallo en modelo candidato #{idx}, conmutando a modelo fallback")
                    continue
            except Exception as exc:
                last_exc = exc
                if idx < len(candidates) - 1 and self._is_transient_error(exc):
                    logger.warning(
                        f"Error transitorio agotado en modelo candidato #{idx} ({type(exc).__name__}), "
                        "conmutando a modelo fallback"
                    )
                    continue
                break

        if last_exc is not None:
            if isinstance(last_exc, ServiceException):
                raise last_exc
            if self._is_timeout_error(last_exc):
                logger.error(f"Timeout de {self.settings.gemini_timeout_seconds}s en llamada LCEL a Gemini")
                raise AiTimeoutException(
                    f"El tiempo de espera para generar la documentación ha expirado ({self.settings.gemini_timeout_seconds}s)."
                ) from last_exc
            logger.error(
                "Error de generación (%s) en candidato %d de %d",
                type(last_exc).__name__, idx + 1, len(candidates),
            )
            if self._is_transient_error(last_exc):
                raise AiUnavailableException(
                    "El proveedor de IA no está disponible temporalmente. Intenta de nuevo en unos minutos."
                ) from last_exc
            raise AiUnavailableException(
                "Fallo en la generación de documentación con Gemini."
            ) from last_exc

        if isinstance(response, AIMessage):
            text = self._extract_text_from_ai_message(response.content)
            metadata = getattr(response, "usage_metadata", None) or {}
            tokens_used = metadata.get("total_tokens", 0)
        elif isinstance(response, str):
            text = response
            tokens_used = 0
        else:
            try:
                text = StrOutputParser().invoke(response)
            except Exception:
                text = self._extract_text_from_ai_message(response)
            tokens_used = 0

        text = self._unwrap_raw_content_string(text)
        return text, tokens_used

    async def generate_full_architecture_docs(
        self,
        repo_url: str,
        repo_name: str,
        file_tree: str,
        manifest_content: str,
        readme_content: str,
        source_code_bundle: str,
        llm: Optional[BaseChatModel] = None,
    ) -> Tuple[str, int]:
        """Ruta directa LCEL: genera el documento completo cuando el contenido cabe en MAX_BUNDLE_CHARS (M-11.2)."""
        raw_bundle = source_code_bundle[: self.settings.max_bundle_chars]
        if raw_bundle and "<untrusted_repo_file" not in raw_bundle:
            raw_bundle = wrap_untrusted_repo_file("source_bundle", raw_bundle)

        inputs = {
            "repo_url": repo_url,
            "repo_name": repo_name,
            "file_tree": file_tree,
            "manifest_content": wrap_untrusted_repo_file("manifest", manifest_content[:4000])
            if manifest_content
            else "Sin manifiesto.",
            "readme_content": wrap_untrusted_repo_file("README", readme_content[:4000])
            if readme_content
            else "Sin README provisto.",
            "source_code_bundle": raw_bundle,
        }

        text, tokens_used = await self._invoke_chain_with_tokens(
            DOCUMENTATION_PROMPT_TEMPLATE, inputs, llm=llm
        )

        stripped = text.strip()
        if stripped == "[OMITIR_DOCUMENTACION]":
            return (
                f"# Documentación: {repo_name}\n\n*El repositorio contiene únicamente archivos de configuración o manifiestos sin lógica de negocio documentable.*",
                tokens_used,
            )

        sanitized = sanitize_llm_markdown(text)
        return sanitized, tokens_used

    async def summarize_group(
        self,
        group_name: str,
        repo_name: str,
        group_files_bundle: str,
        llm: Optional[BaseChatModel] = None,
    ) -> Tuple[str, int]:
        """Fase MAP de Map-Reduce: resume un grupo de archivos en paralelo (M-11.3)."""
        bundle = group_files_bundle
        if bundle and "<untrusted_repo_file" not in bundle:
            bundle = wrap_untrusted_repo_file(group_name, bundle)
        inputs = {
            "group_name": group_name,
            "repo_name": repo_name,
            "group_files_bundle": bundle,
        }
        text, tokens_used = await self._invoke_chain_with_tokens(
            GROUP_SUMMARY_PROMPT_TEMPLATE, inputs, llm=llm
        )
        return text.strip(), tokens_used

    async def compose_from_summaries(
        self,
        repo_url: str,
        repo_name: str,
        file_tree: str,
        manifest_content: str,
        readme_content: str,
        modules_summaries: str,
        llm: Optional[BaseChatModel] = None,
    ) -> Tuple[str, int]:
        """Fase REDUCE de Map-Reduce: consolida los resúmenes en el documento arquitectónico final (M-11.3)."""
        inputs = {
            "repo_url": repo_url,
            "repo_name": repo_name,
            "file_tree": file_tree,
            "manifest_content": wrap_untrusted_repo_file("manifest", manifest_content[:4000])
            if manifest_content
            else "Sin manifiesto.",
            "readme_content": wrap_untrusted_repo_file("README", readme_content[:4000])
            if readme_content
            else "Sin README provisto.",
            "modules_summaries": modules_summaries,
        }
        text, tokens_used = await self._invoke_chain_with_tokens(
            MAP_REDUCE_COMPOSE_PROMPT_TEMPLATE, inputs, llm=llm
        )
        sanitized = sanitize_llm_markdown(text)
        return sanitized, tokens_used

    async def correct_document(
        self,
        previous_draft: str,
        validation_feedback: str,
        llm: Optional[BaseChatModel] = None,
    ) -> Tuple[str, int]:
        """Repetición correctiva tras fallo de validación (M-12.3)."""
        inputs = {
            "previous_draft": previous_draft,
            "validation_feedback": validation_feedback,
        }
        text, tokens_used = await self._invoke_chain_with_tokens(
            CORRECTION_PROMPT_TEMPLATE, inputs, llm=llm
        )
        sanitized = sanitize_llm_markdown(text)
        return sanitized, tokens_used

    async def summarize_module_structured(
        self,
        module_name: str,
        code_content: str,
        llm: Optional[BaseChatModel] = None,
    ) -> ModuleSummarySchema:
        """Salida estructurada con Pydantic para módulos individuales (M-11.4)."""
        model = llm or self.get_llm()
        structured_llm = model.with_structured_output(ModuleSummarySchema, include_raw=True)
        prompt = (
            f"Extrae la estructura del módulo '{module_name}':\n```\n{code_content[:6000]}\n```"
        )
        result = await invoke_measured(structured_llm, prompt, model)
        if result.get("parsing_error"):
            raise result["parsing_error"]
        return result["parsed"]
