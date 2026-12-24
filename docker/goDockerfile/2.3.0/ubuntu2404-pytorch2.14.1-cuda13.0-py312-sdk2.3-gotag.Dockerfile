# PyTorch-for-SAIL 2.14.1 runtime environment on SAIL SDK v2.3

ARG BASE_IMAGE=pkg.flytiger-eco.com/docker_release/ppu:sdk2.2.2-cuda13.0-ubuntu24-py312-20261210
FROM ${BASE_IMAGE}

USER root
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

ARG ALIYUN_PIP_INDEX=https://mirrors.ustc.edu.cn/pypi/simple/
ARG SAIL_PIP_INDEX=https://pkg.flytiger-eco.com/artifactory/api/pypi/pypi_index/simple

ARG SAIL_PACKAGES="\
    triton==3.8.0+v0.1.0.ppu2.3 \
    torch==2.14.1+v0.1.0.ppu2.3 \
    torchvision==0.29.1+v0.1.0.ppu2.3"

ARG NCCL_VERSION=2.3.0
ARG NCCL_OS=ubuntu2404
ARG NCCL_TARBALL=nccl-2.30.4-v13_${NCCL_OS}_sdk-v${NCCL_VERSION}.tar.gz
ARG NCCL_URL=https://pkg.flytiger-eco.com/artifactory/generic-local/NCCL/v${NCCL_VERSION}/${NCCL_TARBALL}
ARG NVSHMEM_URL=https://pkg.flytiger-eco.com/artifactory/generic-local/NVSHMEM/v2.3.0/nvshmem-3.7.2-v13_ubuntu2404-v2.3.0.tar.gz

LABEL org.opencontainers.image.title="PyTorch-for-SAIL SDK v2.3 runtime" \
      org.opencontainers.image.description="PyTorch-for-SAIL 2.14.1 with triton and PCCL ${PCCL_VERSION}"

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    PIP_ROOT_USER_ACTION=ignore \
    PIP_INDEX_URL=${SAIL_PIP_INDEX} \
    PPU_SDK=/usr/local/PPU_SDK \
    NCCL_HOME=/usr/local/pccl \
    NCCL_INCLUDE_DIR=/usr/local/pccl/include \
    NCCL_LIB_DIR=/usr/local/pccl/lib

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        git \
        wget \
        libjpeg-dev \
        libpng-dev \
    && rm -rf /var/lib/apt/lists/*

ENV CARGO_HOME=/usr/local/cargo \
    RUSTUP_HOME=/usr/local/rustup
ENV PATH="${CARGO_HOME}/bin:${PATH}"
RUN curl --proto '=https' --tlsv1.2 --retry 3 --retry-delay 2 -sSf https://sh.rustup.rs \
        | sh -s -- -y --no-modify-path --profile minimal \
    && for tool in "${CARGO_HOME}"/bin/*; do \
        ln -s "${tool}" "/usr/local/bin/$(basename "${tool}")" || exit 1; \
    done \
    && env PATH=/usr/local/bin:/usr/bin:/bin rustc --version \
    && env PATH=/usr/local/bin:/usr/bin:/bin cargo --version \
    && /bin/bash -lc 'rustc --version && cargo --version'

RUN set -eux; \
    if [ -n "${NCCL_URL:-}" ]; then \
        tarball="/tmp/${NCCL_TARBALL}"; \
        curl -fL --retry 3 --retry-delay 2 --connect-timeout 20 -o "${tarball}" "${NCCL_URL}"; \
        rm -rf "${NCCL_HOME}"; \
        tar zxf "${tarball}" -C /usr/local; \
        rm -f "${tarball}"; \
    elif [ -f "${NCCL_INCLUDE_DIR}/pccl.h" ] && [ -e "${NCCL_LIB_DIR}/libpccl.so" ]; then \
        echo "NCCL: using the copy bundled in the base image"; \
    else \
        echo "ERROR: no nCCL; pass --build-arg" >&2; \
        exit 1; \
    fi; \
    test -f "${NCCL_INCLUDE_DIR}/pccl.h"; \
    test -e "${NCCL_LIB_DIR}/libpccl.so"; \
    ls -l "${NCCL_LIB_DIR}"/libpccl.so*

RUN curl -fL --retry 3 --retry-delay 2 --connect-timeout 20 \
        -o /tmp/nvshmem.tar.gz "${NVSHMEM_URL}" \
    && tar zxf /tmp/nvshmem.tar.gz -C /usr/local \
    && rm -f /tmp/nvshmem.tar.gz

ENV SAILSHMEM_ROOT=/usr/local/sailSHMEM
ENV SAILSHMEM_HOME=${SAILSHMEM_ROOT}
ENV SAILSHMEM_DIR=${SAILSHMEM_HOME} \
    NVSHMEM_HOME=${SAILSHMEM_ROOT}/nvshmem_wrapper
ENV NVSHMEM_DIR=${NVSHMEM_HOME} \
    LD_LIBRARY_PATH=${NVSHMEM_HOME}/lib:${SAILSHMEM_HOME}/lib:${LD_LIBRARY_PATH} \
    LIBRARY_PATH=${NVSHMEM_HOME}/lib:${LIBRARY_PATH}

RUN python3 -m pip install --no-cache-dir \
        --index-url "${ALIYUN_PIP_INDEX}" \
        "absl-py==2.1.0" \
        "appdirs==1.4.4" \
        "asttokens==3.0.2" \
        "astunparse==1.6.3" \
        "attrs==26.1.0" \
        "audioread==3.0.1" \
        "build==1.6.1" \
        "cachetools==5.3.3" \
        "certifi==2026.7.22" \
        "cffi==1.17.1" \
        "charset-normalizer==3.5.2" \
        "click==8.3.3" \
        "cloud-tpu-client==0.10" \
        "coloredlogs==15.0.1" \
        "dateparser==1.1.7" \
        "decorator==5.1.1" \
        "dnspython==2.8.0" \
        "elastic-transport==8.17.0" \
        "elasticsearch==8.5.3" \
        "executing==2.2.1" \
        "expecttest==0.3.0" \
        "filelock==4.0.7" \
        "flatbuffers==23.1.4" \
        "fsspec==2026.9.0" \
        "future==0.18.2" \
        "google-api-core==1.34.1" \
        "google-api-python-client==1.8.0" \
        "google-auth==2.29.0" \
        "google-auth-httplib2==0.2.0" \
        "googleapis-common-protos==1.63.0" \
        "httplib2==0.22.0" \
        "huggingface-hub==0.17.3" \
        "humanfriendly==10.0" \
        "hypothesis==6.168.3" \
        "idna==3.20" \
        "importlib_metadata==9.0.1" \
        "intel-openmp==2021.1.1" \
        "iopath==0.1.10" \
        "ipython==9.17.1" \
        "ipython_pygments_lexers==1.1.1" \
        "jedi==0.20.0" \
        "Jinja2==3.1.6" \
        "joblib==1.2.0" \
        "lintrunner==0.13.1" \
        "llvmlite==0.44.0" \
        "MarkupSafe==3.0.3" \
        "matplotlib-inline==0.2.2" \
        "mpmath==1.3.0" \
        "networkx==3.7" \
        "ninja==1.13.2" \
        "numpy==2.5.3" \
        "oauth2client==4.1.3" \
        "optree==0.20.0" \
        "packaging==26.3" \
        "parso==0.8.7" \
        "pathspec==1.1.1" \
        "pexpect==4.9.0" \
        "pillow==12.3.0" \
        "pip==26.2.1" \
        "pooch==1.6.0" \
        "portalocker==2.6.0" \
        "prompt_toolkit==3.0.53" \
        "protobuf==3.20.3" \
        "psutil==7.2.2" \
        "ptyprocess==0.7.0" \
        "pure_eval==0.2.4" \
        "pyasn1==0.6.5" \
        "pyasn1_modules==0.4.0" \
        "pybind11==3.1.0" \
        "pycparser==2.21" \
        "Pygments==2.21.0" \
        "pyparsing==3.0.8" \
        "pyproject_hooks==1.3.3" \
        "python-dateutil==2.8.2" \
        "python-etcd==0.4.5" \
        "pytz==2022.1" \
        "pytz-deprecation-shim==0.1.0.post0" \
        "PyYAML==6.0.3" \
        "regex==2024.11.6" \
        "requests==2.34.2" \
        "rsa==4.9" \
        "safetensors==0.4.0" \
        "scikit-learn==1.4.2" \
        "scikit_build_core==1.1.0" \
        "scipy==1.18.1" \
        "setuptools==81.0.0" \
        "six==1.17.0" \
        "sortedcontainers==2.4.0" \
        "SoundFile==0.14.0" \
        "spin==0.18" \
        "stack-data==0.6.3" \
        "sympy==1.14.0" \
        "tbb==2021.1.1" \
        "threadpoolctl==3.1.0" \
        "tifffile==2022.10.10" \
        "tlparse==0.3.20" \
        "tokenizers==0.20.3" \
        "tqdm==4.64.0" \
        "traitlets==5.16.1" \
        "typing_extensions==4.16.0" \
        "tzdata==2022.7" \
        "tzlocal==4.2" \
        "uritemplate==3.0.1" \
        "urllib3==1.26.20" \
        "cmake==4.4.3" \
        "uv==0.12.21" \
        "wcwidth==0.9.1" \
        "zipp==4.1.0"

RUN source "${PPU_SDK}/envsetup.sh" >/dev/null \
    && source "${NCCL_HOME}/envsetup.sh" release >/dev/null \
    && for spec in ${SAIL_PACKAGES}; do \
        echo "==> Installing ${spec}" \
        && python3 -m pip install \
            --no-cache-dir \
            --no-deps \
            --index-url "${SAIL_PIP_INDEX}" \
            "${spec}" \
        || exit 1; \
    done \
    && for spec in ${SAIL_PACKAGES}; do \
        python3 -m pip show "${spec%%==*}" | grep -E '^(Name|Version):' || exit 1; \
    done \
    && python3 -m pip check

RUN source "${PPU_SDK}/envsetup.sh" >/dev/null \
    && source "${NCCL_HOME}/envsetup.sh" release >/dev/null \
    && python3 -c 'import torch, triton; print("torch", torch.__version__, "triton", triton.__version__, "distributed", torch.distributed.is_available())'

WORKDIR /workspace
CMD ["/bin/bash"]