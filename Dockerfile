FROM vllm/vllm-openai:latest
WORKDIR /workspace/solokv
ENV SOLOKV_IN_DOCKER=1
COPY pyproject.toml README.md LICENSE NOTICE ./
COPY src ./src
RUN pip install --no-cache-dir --no-deps . && pip install --no-cache-dir modelscope
EXPOSE 8000
ENTRYPOINT ["solokv", "serve"]
