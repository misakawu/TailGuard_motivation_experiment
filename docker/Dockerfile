FROM nvcr.io/nvidia/l4t-cuda:12.6.11-runtime

# 避免 apt 交互式提示
ENV DEBIAN_FRONTEND=noninteractive

# 基础工具 + Python 开发环境
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    git \
    curl \
    wget \
    vim \
    nano \
    tmux \
    htop \
    net-tools \
    iputils-ping \
    python3 \
    python3-pip \
    python3-dev \
    python3-venv \
    && rm -rf /var/lib/apt/lists/*

# 升级 pip
RUN python3 -m pip install --no-cache-dir --upgrade pip setuptools wheel

# 安装 Python 依赖（可选）
COPY docker/requirements.txt /tmp/requirements.txt
RUN pip3 install --no-cache-dir -r /tmp/requirements.txt

# 让容器内的 python 指向 python3
RUN ln -sf /usr/bin/python3 /usr/local/bin/python

# 创建与宿主机 UID/GID 匹配的用户
ARG USER_ID=1000
ARG GROUP_ID=1000

RUN groupadd -g ${GROUP_ID} dev 2>/dev/null || true && \
    useradd -m -u ${USER_ID} -g ${GROUP_ID} -s /bin/bash dev 2>/dev/null || true && \
    mkdir -p /home/dev/.cache && \
    chown -R ${USER_ID}:${GROUP_ID} /home/dev

ENV HOME=/home/dev

# 工作目录
WORKDIR /workspace

# 默认启动 bash
CMD ["bash"]
