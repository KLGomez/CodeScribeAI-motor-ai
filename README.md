# CodeScribe AI — AI Service (`CodeScribeAI-motor-ai`)

> **Microservicio de Inspección de Código Fuente y Generación de Documentación Técnica con FastAPI, Google GenAI SDK (Gemini) y PyGithub.**

---

## 🧠 Descripción del Servicio

El **Servicio de IA de CodeScribe** es el motor cognitivo encargado de:
- **Rastreo Eficiente mediante Git Trees API:** Indexación recursiva de árboles de directorios con una sola petición HTTP (`recursive=True`), protegiendo las cuotas de peticiones a GitHub.
- **Filtrado Semántico Anti-Ruido:** Exclusión automática de binarios, archivos de mapas, lockfiles, código compilado y dependencias externas.
- **Priorización Inteligente de Archivos:** Ordenamiento heurístico que sitúa manifiestos (`package.json`, `pyproject.toml`, etc.), puntos de entrada y lógica de negocio en la ventana de contexto prioritario.
- **Síntesis Arquitectónica con Google Gemini:** Modelos `gemini-3.8-flash` (principal) con respaldo configurable (`gemini-3.6-flash`, `gemini-3.5-flash-lite`) y orquestación LangChain / LangGraph, configurados con rol de *Senior Software Architect*, exigiendo cero transcripción de código, diagramas Mermaid interactivos y detalle de entradas/salidas/efectos.
- **Concurrencia y Resiliencia:** Control de concurrencia mediante semáforo (`MAX_CONCURRENT_ANALYSES=3`), retroceso exponencial ante rate limits de Gemini y ejecución asíncrona no bloqueante con `asyncio.to_thread`.
- **Seguridad en Red Privada:** Acceso protegido obligatoriamente por la cabecera `X-Internal-Secret`. El servicio no debe tener puertos expuestos a internet público; opera exclusivamente dentro de la red interna de contenedores.

---

## 🛠️ Stack Tecnológico

- **Framework Web:** [FastAPI](https://fastapi.tiangolo.com/) (0.115+)
- **Servidor ASGI:** [Uvicorn](https://www.uvicorn.org/) (0.34+)
- **SDK de Inteligencia Artificial:** [langchain-google-genai](https://pypi.org/project/langchain-google-genai/) / [google-genai](https://pypi.org/project/google-genai/) (Gemini 3.8 Flash / 3.6 Flash / 3.5 Flash Lite) y [LangGraph](https://langchain-ai.github.io/langgraph/)
- **Cliente de GitHub:** [PyGithub](https://pygithub.readthedocs.io/) (2.5+)
- **Validación y Configuración:** [Pydantic v2](https://docs.pydantic.dev/) + [Pydantic Settings](https://docs.pydantic.dev/latest/concepts/pydantic_settings/)
- **Linter y Pruebas:** Ruff, Pytest

---

## ⚙️ Variables de Entorno

| Variable | Tipo / Valor | Obligatoria en Prod | Descripción |
|---|---|:---:|---|
| `PORT` | `8000` | No | Puerto interno ASGI en el que escucha Uvicorn (default: `8000`). |
| `ENVIRONMENT` | `production` / `development` | **Sí** | Entorno de ejecución (habilita validaciones estrictas al iniciar). |
| `GEMINI_API_KEY` | String secreto | **Sí** | Clave de API oficial de Google AI Studio / Gemini API. |
| `GEMINI_MODEL` | `gemini-3.8-flash` | No | Modelo de lenguaje primario para generación (default: `gemini-3.8-flash`). |
| `GEMINI_FALLBACK_MODELS` | `gemini-3.6-flash,gemini-3.5-flash-lite` | No | Lista de modelos de respaldo ante fallos transitorios (default: `gemini-3.6-flash,gemini-3.5-flash-lite`). |
| `GEMINI_MAX_OUTPUT_TOKENS` | `8192` | No | Límite máximo de tokens de salida por llamada al LLM (default: `8192`). |
| `GEMINI_TIMEOUT_SECONDS` | `60` | No | Timeout por llamada individual al modelo Gemini (default: `60`). |
| `ANALYSIS_TIMEOUT_SECONDS` | `300` | No | Timeout global máximo del análisis completo en LangGraph (default: `300`). |
| `PAUSE_ANALYSES` | `false` | No | Kill-switch operativo: retorna `503 SERVICE_PAUSED` en `/analyze` y `/ready` si es `true`. |
| `AI_SERVICE_SECRET` | String (>= 16 chars) | **Sí** | Secreto requerido en la cabecera HTTP `X-Internal-Secret`. |
| `GITHUB_FALLBACK_TOKEN` | Token GitHub | No | Token de lectura para repositorios analizados sin token de usuario. |
| `CORS_ORIGINS` / `ALLOWED_ORIGINS` | Lista separada por comas | No | Orígenes autorizados por CORS (por defecto vacío en red interna). |
| `MAX_CONCURRENT_ANALYSES` | `3` | No | Límite de análisis simultáneos para proteger memoria y cuotas. |
| `MAX_FILES_PER_REPO` | `40` | No | Máximo de archivos descargados desde GitHub antes de seleccionar/Map-Reduce. |
| `MAX_SOURCE_FILES` | `20` | No | Máximo de archivos fuente incluidos en el prompt directo (dispara Map-Reduce si se supera). |
| `MAX_CHARS_PER_FILE` | `6000` | No | Límite de caracteres capturados por archivo individual. |
| `MAX_BUNDLE_CHARS` | `80000` | No | Tamaño máximo en caracteres del paquete total enviado al LLM. |

---

## 📡 Endpoints del Servicio

| Verbo | Ruta | Cabecera Requerida | Descripción |
|---|---|:---:|---|
| `GET` | `/health` | Ninguna | Liveness check: diagnóstico de salud, modelo configurado y estado de la API. |
| `GET` | `/ready` | Ninguna | Readiness check: retorna `200` si está listo o `503` si falta API key o está pausado. |
| `POST` | `/analyze` | `X-Internal-Secret` | Analiza el repositorio de GitHub y genera la documentación técnica. |

### Contrato de Respuesta `POST /analyze`:
```json
{
  "documentation": "# Arquitectura del Sistema...",
  "filesAnalyzed": 14,
  "filesTotal": 42,
  "truncated": false
}
```

En caso de error, responde con formato tipificado:
```json
{
  "detail": {
    "code": "REPO_NOT_FOUND",
    "message": "El repositorio solicitado no existe o es privado."
  }
}
```

---

## 🔍 Alcance y Límites del Análisis

- **Capacidad de Contexto:** El servicio procesa hasta un máximo de **20 archivos prioritarios** con un tope de **6.000 caracteres por archivo** y un límite acumulado de **80.000 caracteres**. Repositorios que superen estos límites serán documentados con base en los archivos más críticos de su arquitectura, marcando la propiedad `truncated: true`.
- **Aislamiento de Red:** Este contenedor no expone puertos públicos. Se comunica exclusivamente a través de la red privada interna de Docker con el contenedor del Backend.

---

## 🚀 Puesta en Marcha Local

### 1. Crear y Activar Entorno Virtual
```bash
python -m venv .venv

# En Windows:
.venv\Scripts\activate

# En Linux / macOS:
source .venv/bin/activate
```

### 2. Instalar Dependencias
```bash
pip install -r requirements.txt -r requirements-dev.txt
```

### 3. Iniciar Servidor ASGI
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

---

## 🧪 Pruebas y Calidad de Código

```bash
# Ejecutar suite de pruebas con Pytest
pytest -q

# Validar estilo y sintaxis con Ruff
ruff check .

# Compilación y verificación de contenedor Docker (no-root)
docker build -t codescribe-ai .
```

## Medición de llamadas y revisión del repositorio

POST /analyze acepta remainingMs como límite adicional, incluida la espera por concurrencia. Las respuestas incluyen commitSha y calls. Cada intento registra model, completed, inputTokens, outputTokens y totalTokens. Los valores desconocidos quedan en null. Si el análisis falla después de comenzar, detail.calls conserva las métricas disponibles. La medición no almacena instrucciones ni código. Los reintentos transitorios de Gemini se limitan a dos intentos por modelo candidato en LLMService.

POST /revision recibe repoUrl y devuelve commitSha o null si no se puede confirmar una revisión pública. Ambos endpoints requieren la credencial interna. La descarga del análisis fija la revisión de la rama predeterminada al comenzar.

## Diagnóstico de Gemini

Desde la raíz del motor, con las dependencias instaladas y la clave en el entorno local, ejecutá:

```sh
python -m app.check_gemini
```

Consulta los metadatos de los modelos configurados y comprueba si anuncian
`generateContent`. No genera texto ni verifica el saldo disponible. El archivo
`.env` del motor puede elegir un modelo distinto al del Compose de la raíz.

Para probar la generación elegí un identificador de la lista anterior. Por ejemplo,
si está configurado el modelo de la plantilla:

```sh
python -m app.check_gemini --generate gemini-3.8-flash
```

Esta segunda prueba consume cuota de Gemini fuera del contador del backend.
Envía una función de suma ficticia sin leer repositorios, usa solo el modelo
seleccionado y admite hasta dos intentos ante errores transitorios. Comprueba
el formato del documento y muestra los intentos y tokens informados.
Un código de salida distinto de cero indica que la comprobación falló o quedó
incompleta. Si los análisis están pausados, el diagnóstico se detiene.

### Si Gemini devuelve 503

1. Revisá en el arranque del motor cuántos modelos alternativos quedaron configurados.
   Si omitís `GEMINI_FALLBACK_MODELS`, se aplican los valores predeterminados. Si la
   dejás vacía o repetís únicamente el modelo principal, no queda ningún respaldo.
   Los alias con prefijo `models/` cuentan como el mismo modelo.
2. Comprobá el resultado de cada intento en el mismo trabajo. Ante dos respuestas
   503 consecutivas, el motor pasa al siguiente modelo configurado si queda tiempo.
   Un 403 corta la cadena. Verificá los permisos antes de volver a probar.
3. Distinguí una pausa explícita (`SERVICE_PAUSED`) de un fallo del proveedor
   (`AI_UNAVAILABLE`). Una lista de llamadas vacía confirma que el motor no inició
   el consumo. Si falta la lista o faltan métricas de tokens, el consumo es incierto.
4. Para reproducir estos casos sin consumir cuota, ejecutá
   `python -m pytest -q tests/test_gemini_transport.py`. Las pruebas usan FastAPI
   y el SDK instalado, con respuestas HTTP simuladas y un repositorio ficticio.
