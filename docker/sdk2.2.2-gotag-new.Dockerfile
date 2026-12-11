t-head-new
# PyTorch-for-SAIL 2.14.1 runtime environment on T-Head SAIL SDK v2.2.2 (hggcrt3).

ARG BASE_IMAGE=pkg.flytiger-eco.com/docker_release/ppu:sdk2.2.2-cuda13.0-ubuntu24-py312-20261210
FROM ${BASE_IMAGE}

USER root
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

ARG ALIYUN_PIP_INDEX=https://mirrors.aliyun.com/pypi/simple/
ARG SAIL_PIP_INDEX=https://pkg.flytiger-eco.com/artifactory/api/pypi/pypi_index/simple

ARG SAIL_PACKAGES="\
    triton==3.8.0+v0.1.0.ppu2.2.0 \
    torch==2.14.1+v0.1.0.ppu2.2.2"

ARG PCCL_VERSION=2.2.3
ARG PCCL_HGGCRT=hggcrt3
ARG PCCL_OS=ubuntu2404
ARG PCCL_TARBALL=pccl_${PCCL_HGGCRT}_${PCCL_OS}-v${PCCL_VERSION}.tar.gz
ARG PCCL_URL=https://download.t-head.cn/artifactory/ptgai-generic-release/COMM/v${PCCL_VERSION}/${PCCL_TARBALL}

LABEL org.opencontainers.image.title="PyTorch-for-SAIL SDK v2.2.2 runtime" \
      org.opencontainers.image.description="PyTorch-for-SAIL 2.14.1 with triton and PCCL ${PCCL_VERSION}"

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    PIP_ROOT_USER_ACTION=ignore \
    PIP_INDEX_URL=${SAIL_PIP_INDEX} \
    PPU_SDK=/usr/local/PPU_SDK \
    PCCL_HOME=/usr/local/pccl \
    PCCL_INCLUDE_DIR=/usr/local/pccl/include \
    PCCL_LIB_DIR=/usr/local/pccl/lib

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        git \
        wget \
        libjpeg-dev \
        libpng-dev \
    && rm -rf /var/lib/apt/lists/*
ENV PATH="/root/.cargo/bin:${PATH}"
RUN curl --proto '=https' --tlsv1.2 --retry 3 --retry-delay 2 -sSf https://sh.rustup.rs \
        | sh -s -- -y --no-modify-path --profile minimal \
    && rustc --version && cargo --version

RUN set -eux; \
    if [ -n "${PCCL_URL:-}" ]; then \
        tarball="/tmp/${PCCL_TARBALL}"; \
        curl -fL --retry 3 --retry-delay 2 --connect-timeout 20 -o "${tarball}" "${PCCL_URL}"; \
        rm -rf "${PCCL_HOME}"; \
        tar zxf "${tarball}" -C /usr/local; \
        rm -f "${tarball}"; \
    elif [ -f "${PCCL_INCLUDE_DIR}/pccl.h" ] && [ -e "${PCCL_LIB_DIR}/libpccl.so" ]; then \
        echo "PCCL: using the copy bundled in the base image"; \
    else \
        echo "ERROR: no PCCL; pass --build-arg PCCL_URL=<${PCCL_TARBALL} link from https://developer.t-head.cn/download/index.html>" >&2; \
        exit 1; \
    fi; \
    test -f "${PCCL_INCLUDE_DIR}/pccl.h"; \
    test -e "${PCCL_LIB_DIR}/libpccl.so"; \
    ls -l "${PCCL_LIB_DIR}"/libpccl.so*

RUN python3 -m pip install --no-cache-dir \
        --index-url "${ALIYUN_PIP_INDEX}" \
        "asttokens==3.0.2" \
        "build==1.6.1" \
        "certifi==2026.7.22" \
        "charset-normalizer==3.5.2" \
        "click==8.3.3" \
        "cmake==4.4.3" \
        "dnspython==2.8.0" \
        "executing==2.2.1" \
        "expecttest==0.3.0" \
        "filelock==4.0.7" \
        "fsspec==2026.9.0" \
        "hypothesis==6.168.3" \
        "idna==3.20" \
        "importlib_metadata==9.0.1" \
        "ipython==9.17.1" \
        "ipython_pygments_lexers==1.1.1" \
        "jedi==0.20.0" \
        "Jinja2==3.1.6" \
        "lintrunner==0.13.1" \
        "MarkupSafe==3.0.3" \
        "matplotlib-inline==0.2.2" \
        "mpmath==1.3.0" \
        "networkx==3.7" \
        "ninja==1.13.2" \
        "numpy==2.5.3" \
        "optree==0.20.0" \
        "packaging==26.3" \
        "parso==0.8.7" \
        "pathspec==1.1.1" \
        "pexpect==4.9.0" \
        "pillow==12.3.0" \
        "pip==26.2.1" \
        "prompt_toolkit==3.0.53" \
        "psutil==7.2.2" \
        "ptyprocess==0.7.0" \
        "pure_eval==0.2.4" \
        "Pygments==2.21.0" \
        "pyproject_hooks==1.3.3" \
        "python-etcd==0.4.5" \
        "PyYAML==6.0.3" \
        "requests==2.34.2" \
        "scikit_build_core==1.1.0" \
        "setuptools==81.0.0" \
        "six==1.17.0" \
        "sortedcontainers==2.4.0" \
        "spin==0.18" \
        "stack-data==0.6.3" \
        "sympy==1.14.0" \
        "traitlets==5.16.1" \
        "typing_extensions==4.16.0" \
        "urllib3==2.8.0" \
        "uv==0.12.21" \
        "wcwidth==0.9.1" \
        "wheel==0.48.0" \
        "zipp==4.1.0"

RUN source "${PPU_SDK}/envsetup.sh" >/dev/null \
    && source "${PCCL_HOME}/envsetup.sh" release >/dev/null \
    && for spec in ${SAIL_PACKAGES}; do \
        echo "==> Installing ${spec}" \
        && HGGCRT_VERSION="${PCCL_HGGCRT}" python3 -m pip install \
            --no-cache-dir \
            --no-deps \
            --only-binary=:all: \
            --index-url "${SAIL_PIP_INDEX}" \
            "${spec}" \
        || exit 1; \
    done \
    && for spec in ${SAIL_PACKAGES}; do \
        python3 -m pip show "${spec%%==*}" | grep -E '^(Name|Version):' || exit 1; \
        python3 -c \
            'import sys; from importlib.metadata import version; name, expected = sys.argv[1].split("==", 1); actual = version(name); assert actual == expected, (name, actual, expected)' \
            "${spec}" || exit 1; \
    done \
    && python3 -m pip check

RUN source "${PPU_SDK}/envsetup.sh" >/dev/null \
    && source "${PCCL_HOME}/envsetup.sh" release >/dev/null \
    && echo "hgcc: $(hgcc --version 2>&1 | head -1)" \
    && python3 -c 'import torch, triton; print("torch", torch.__version__, "triton", triton.__version__, "distributed", torch.distributed.is_available())'

WORKDIR /workspace
CMD ["/bin/bash"]