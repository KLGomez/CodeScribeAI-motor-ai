"""Diagnóstico explícito de Gemini con una muestra sintética y sin acceso a GitHub."""
import argparse
import asyncio
from urllib.parse import quote

import httpx

from app.config import get_settings
from app.core.exceptions import ServiceException
from app.graph.nodes import validate_node
from app.services.llm_service import LLMService
from app.services.usage import Usage, current_usage


async def check_model(client: httpx.AsyncClient, model: str) -> bool:
    response = await client.get("models/" + quote(model, safe=""))
    if response.status_code != 200:
        print(f"{model}: HTTP {response.status_code}")
        return False
    available = "generateContent" in response.json().get("supportedGenerationMethods", [])
    print(f"{model}: generateContent {'disponible' if available else 'ausente'}")
    return available


async def generate(model: str) -> bool:
    service = LLMService()
    usage = Usage()
    token = current_usage.set(usage)
    try:
        document, tokens = await service.generate_full_architecture_docs(
            repo_url="https://github.com/example/suma",
            repo_name="suma",
            file_tree="suma.py",
            manifest_content="",
            readme_content="# Suma de dos números",
            source_code_bundle="def sumar(a, b):\n    return a + b",
            llm=service._build_llm(model),
        )
        result = validate_node({"document": document, "attempts": 1})
        ok = result["is_valid"] and len(result["sections"]) >= 6
        print(f"{model}: documento válido={ok}, tokens informados={tokens}")
        return ok
    finally:
        current_usage.reset(token)
        print(f"Intentos de generación: {len(usage.calls)}")


async def main(selected: str | None) -> int:
    settings = get_settings()
    if not settings.gemini_api_key or settings.pause_analyses:
        print("Falta la clave de Gemini o los análisis están pausados.")
        return 1
    models = settings.gemini_candidates
    if selected is not None and selected not in models:
        print("El modelo solicitado no figura en la configuración.")
        return 1
    async with httpx.AsyncClient(
        base_url="https://generativelanguage.googleapis.com/v1beta/",
        headers={"x-goog-api-key": settings.gemini_api_key},
        timeout=10,
    ) as client:
        if selected is not None:
            return 0 if await check_model(client, selected) and await generate(selected) else 1
        results = [await check_model(client, model) for model in models]
        return 0 if all(results) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate", metavar="MODELO", help="Genera una muestra real y consume cuota.")
    try:
        raise SystemExit(asyncio.run(main(parser.parse_args().generate)))
    except ServiceException as exc:
        raise SystemExit(f"Error del motor: {exc.code}") from None
    except Exception as exc:
        raise SystemExit(f"Diagnóstico incompleto: {type(exc).__name__}") from None
