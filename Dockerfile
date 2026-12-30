FROM vllm/vllm-openai:v0.36.0
WORKDIR /workspace/solokv
ENV SOLOKV_IN_DOCKER=1
COPY pyproject.toml README.md LICENSE NOTICE THIRD_PARTY_NOTICES.md ./
COPY src ./src
RUN pip install --no-cache-dir --no-deps . && pip install --no-cache-dir modelscope
EXPOSE 8000
ENTRYPOINT ["solokv", "serve"]
