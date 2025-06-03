FROM nvidia/cuda:12.1.0-cudnn8-runtime-ubuntu22.04
# FROM nvidia/cuda:11.3.1-cudnn8-runtime-ubuntu20.04
ARG DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
  wget \
  git \
  curl \
  software-properties-common

RUN add-apt-repository ppa:deadsnakes/ppa
RUN apt-get update && apt-get install -y --no-install-recommends \
  python3.12 \
  python3-distutils

RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.12 1

# RUN curl -sS https://bootstrap.pypa.io/get-pip.py | python3
# RUN pip install --upgrade pip
RUN curl -sSL https://install.python-poetry.org | python3 -
ENV PATH="$PATH:/root/.local/bin"
RUN poetry config virtualenvs.create false  

COPY . /

RUN poetry install --no-cache --no-root
