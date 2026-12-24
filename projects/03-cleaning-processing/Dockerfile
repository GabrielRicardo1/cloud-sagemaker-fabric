# Workstation environment for project 3: Python, AWS CLI and boto3 to prepare the account and launch the job.
# One file for Intel and ARM: BuildKit fills TARGETARCH with amd64 or arm64.
#
#   docker build -t cleaning-processing .
#   docker run -it --rm -v ~/.aws:/root/.aws:ro cleaning-processing
FROM python:3.12-slim

ARG TARGETARCH
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl unzip ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && case "$TARGETARCH" in arm64) ARCH=aarch64 ;; *) ARCH=x86_64 ;; esac \
    && curl -sSL "https://awscli.amazonaws.com/awscli-exe-linux-$ARCH.zip" -o /tmp/awscli.zip \
    && unzip -q /tmp/awscli.zip -d /tmp \
    && /tmp/aws/install \
    && rm -rf /tmp/aws /tmp/awscli.zip

WORKDIR /project
COPY requirements-container.txt .
RUN pip install --no-cache-dir -r requirements-container.txt

COPY *.py ./
COPY data/ data/

CMD ["bash"]
