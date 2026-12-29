# Toolchain for building mini-ckks and cross-checking it against OpenFHE.
FROM ubuntu:24.04
RUN apt-get update \
 && apt-get install -y --no-install-recommends g++ cmake ninja-build python3 python3-venv libgomp1 ca-certificates \
 && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/venv && /opt/venv/bin/pip install --no-cache-dir openfhe==1.6.2.0.24.4
WORKDIR /src
