# Imagen para Hugging Face Spaces (SDK docker). Copiar este archivo a la RAIZ del repositorio del Space.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1

RUN useradd -m -u 1000 usuario
WORKDIR /home/usuario/app

# Dependencias primero (aprovecha la cache de capas). Incluye torch CPU via --extra-index-url.
COPY app/requirements_app.txt app/requirements_app.txt
RUN pip install -r app/requirements_app.txt

COPY --chown=usuario:usuario . .
USER usuario

EXPOSE 8501
CMD ["streamlit", "run", "app/app.py", "--server.port=8501", "--server.address=0.0.0.0", \
     "--server.headless=true", "--server.enableXsrfProtection=false", "--server.enableCORS=false", \
     "--browser.gatherUsageStats=false"]
