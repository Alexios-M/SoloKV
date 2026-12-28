FROM vllm/vllm-openai:latest
WORKDIR /workspace/solokv
COPY pyproject.toml README.md LICENSE NOTICE ./
COPY src ./src
RUN pip install --no-cache-dir --no-deps . && pip install --no-cache-dir modelscope
ENTRYPOINT ["solokv", "serve"]
