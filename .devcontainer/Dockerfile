FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y \
    git \
    build-essential \
    make \
    gcc \
    g++ \
    gfortran \
    cmake \
    wget \
    curl \
    unzip \
    file \
    python3 \
    python3-pip \
    python3-venv \
    python3-dev \
    && rm -rf /var/lib/apt/lists/*

# Clone RTKLIB stable
WORKDIR /opt
RUN git clone https://github.com/tomojitakasu/RTKLIB.git

WORKDIR /opt/RTKLIB
RUN git checkout rtklib_2.4.3

# Сначала собираем IERS 
WORKDIR /opt/RTKLIB/lib/iers/gcc
RUN make

# Потом rnx2rtkp
WORKDIR /opt/RTKLIB/app/consapp/rnx2rtkp/gcc
RUN make

# Добавляем в PATH
RUN ln -s /opt/RTKLIB/app/consapp/rnx2rtkp/gcc/rnx2rtkp /usr/local/bin/rnx2rtkp

WORKDIR /workspace