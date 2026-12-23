# Ambiente de trabalho do projeto 3: Python, AWS CLI e boto3 para preparar a conta e disparar o job.
# Um arquivo só para Intel e ARM: o BuildKit preenche TARGETARCH com amd64 ou arm64.
#
#   docker build -t limpeza-processing .
#   docker run -it --rm -v ~/.aws:/root/.aws:ro limpeza-processing
FROM python:3.12-slim

ARG TARGETARCH
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl unzip ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && case "$TARGETARCH" in arm64) ARQ=aarch64 ;; *) ARQ=x86_64 ;; esac \
    && curl -sSL "https://awscli.amazonaws.com/awscli-exe-linux-$ARQ.zip" -o /tmp/awscli.zip \
    && unzip -q /tmp/awscli.zip -d /tmp \
    && /tmp/aws/install \
    && rm -rf /tmp/aws /tmp/awscli.zip

WORKDIR /projeto
COPY requirements-container.txt .
RUN pip install --no-cache-dir -r requirements-container.txt

COPY *.py ./
COPY dados/ dados/

CMD ["bash"]
