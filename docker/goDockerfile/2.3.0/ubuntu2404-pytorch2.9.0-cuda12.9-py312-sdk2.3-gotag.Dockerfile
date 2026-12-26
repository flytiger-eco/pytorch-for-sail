ARG BASE_IMAGE=pkg.flytiger-eco.com/docker_release/ppu:sdk2.2.0-cuda12.9-ubuntu24-py312-20261016
FROM ${BASE_IMAGE}

USER root
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

ARG PYPI_INDEX_URL=https://mirrors.ustc.edu.cn/pypi/simple/
ARG SAIL_PIP_INDEX=https://pkg.flytiger-eco.com/artifactory/api/pypi/pypi_index/simple

ARG SAIL_PACKAGES="\
    torch==2.9.0+v0.2.0.ppu2.3 \
    torchvision==0.24.0+v0.1.0.ppu2.3 \
    triton==3.5.0+v0.2.0.ppu2.2.0"

ARG NCCL_VERSION=2.3.0
ARG NCCL_OS=ubuntu2404
ARG NCCL_TARBALL=nccl-2.30.4-v13_${NCCL_OS}_sdk-v${NCCL_VERSION}.tar.gz
ARG NCCL_URL=https://pkg.flytiger-eco.com/artifactory/generic-local/NCCL/v${NCCL_VERSION}/${NCCL_TARBALL}
ARG NVSHMEM_URL=https://pkg.flytiger-eco.com/artifactory/generic-local/NVSHMEM/v2.3.0/nvshmem-3.7.2-v13_ubuntu2404-v2.3.0.tar.gz

LABEL org.opencontainers.image.title="PyTorch-for-SAIL SDK v2.3 runtime" \
      org.opencontainers.image.description="PyTorch-for-SAIL 2.10 with triton and NCCL ${NCCL_VERSION} (SAIL / nccl)"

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
    && rm -rf /var/lib/apt/lists/* \
    && git config --global --add safe.directory '*'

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
        echo "ERROR: no NCCL; pass --build-arg" >&2; \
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
        --timeout 300 \
        --retries 5 \
        --index-url "${PYPI_INDEX_URL}" \
        "absl-py==2.1.0" \
        "addict==2.4.0" \
        "annotated-types==0.8.0" \
        "appdirs==1.4.4" \
        "astunparse==1.6.3" \
        "attrs==26.1.0" \
        "audioread==3.0.1" \
        "cachetools==5.3.3" \
        "certifi==2022.9.24" \
        "cffi==1.15.0" \
        "charset-normalizer==2.0.12" \
        "cloud-tpu-client==0.10" \
        "coloredlogs==15.0.1" \
        "contourpy==1.3.3" \
        "cycler==0.12.1" \
        "dataclasses==0.6" \
        "dateparser==1.1.7" \
        "decorator==5.1.1" \
        "dill==0.4.1" \
        "dm-tree==0.1.8" \
        "elastic-transport==8.4.0" \
        "elasticsearch==8.5.3" \
        "et_xmlfile==2.0.0" \
        "execnet==2.1.2" \
        "expecttest==0.2.1" \
        "filelock==3.6.0" \
        "flatbuffers==23.1.4" \
        "fonttools==4.69.1" \
        "fsspec==2023.5.0" \
        "future==0.18.2" \
        "gast==0.6.0" \
        "google-api-core==1.34.1" \
        "google-api-python-client==1.8.0" \
        "google-auth==2.29.0" \
        "google-auth-httplib2==0.2.0" \
        "googleapis-common-protos==1.63.0" \
        "grpcio==1.86.1" \
        "hf-xet==1.8.2" \
        "httplib2==0.22.0" \
        "huggingface_hub==0.36.2" \
        "humanfriendly==10.0" \
        "hypothesis==6.103.4" \
        "idna==3.3" \
        "importlib-metadata==4.11.3" \
        "iniconfig==2.3.1" \
        "intel-openmp==2021.1.1" \
        "Jinja2==3.1.2" \
        "joblib==1.1.1" \
        "jsonschema==4.26.0" \
        "jsonschema-specifications==2025.9.1" \
        "kaldi-native-fbank==1.22.3" \
        "kiwisolver==1.5.1" \
        "lark==1.2.2" \
        "llvmlite==0.42.0" \
        "Markdown==3.11.4" \
        "markdown-it-py==4.4.0" \
        "MarkupSafe==2.1.3" \
        "matplotlib==3.11.2" \
        "mdurl==0.1.2" \
        "mkl==2021.1.1" \
        "mkl-include==2021.1.1" \
        "ml_dtypes==0.5.4" \
        "mmengine==0.10.7" \
        "mpmath==1.2.1" \
        "networkx==3.0" \
        "ninja==1.10.0" \
        "numpy==1.26.0" \
        "nvidia-dali-cuda120==1.44.0" \
        "nvidia-ml-py==12.575.51" \
        "oauth2client==4.1.3" \
        "opencv-python==4.11.0.86" \
        "openpyxl==3.1.5" \
        "optree==0.13.0" \
        "packaging==26.3" \
        "pandarallel==1.6.5" \
        "pandas==2.2.3" \
        "pip==24.0" \
        "platformdirs==4.16.0" \
        "pluggy==1.7.0" \
        "pooch==1.6.0" \
        "portalocker==2.6.0" \
        "protobuf==3.20.3" \
        "psutil==7.2.2" \
        "pyasn1==0.6.5" \
        "pyasn1_modules==0.4.0" \
        "pycocotools==2.0.11" \
        "pycountry==26.2.16" \
        "pycparser==2.21" \
        "Pygments==2.21.0" \
        "pyparsing==3.0.8" \
        "pytest==9.2.0" \
        "pytest-progress==1.2.3" \
        "pytest-xdist==3.6.1" \
        "python-dateutil==2.8.2" \
        "pytz==2022.1" \
        "pytz-deprecation-shim==0.1.0.post0" \
        "PyYAML==6.0.2" \
        "referencing==0.37.0" \
        "regex==2022.10.31" \
        "requests==2.27.1" \
        "rich==15.0.0" \
        "rpds-py==2026.9.1" \
        "rsa==4.9" \
        "safetensors==0.4.5" \
        "scikit-learn==1.3.2" \
        "scipy==1.11.3" \
        "setuptools==69.5.1" \
        "shapely==2.2.0" \
        "six==1.16.0" \
        "sortedcontainers==2.4.0" \
        "soundfile==0.13.1" \
        "sympy==1.14.0" \
        "tbb==2021.1.1" \
        "tensorboard==2.18.0" \
        "tensorboard-data-server==0.7.2" \
        "termcolor==3.4.0" \
        "terminaltables==3.1.10" \
        "threadpoolctl==3.1.0" \
        "tifffile==2022.10.10" \
        "tiktoken==0.14.0" \
        "tlparse==0.3.20" \
        "tokenizers==0.21.0" \
        "tqdm==4.64.0" \
        "transformers==4.55.2" \
        "typing_extensions==4.16.0" \
        "tzdata==2022.7" \
        "tzlocal==4.2" \
        "uritemplate==3.0.1" \
        "urllib3==1.26.20" \
        "Werkzeug==3.1.9" \
        "wheel==0.45.1" \
        "yapf==0.43.0" \
        "zipp==3.8.0"

RUN python3 -m pip install --no-cache-dir \
        --no-deps \
        --index-url "${PYPI_INDEX_URL}" \
        "iopath==0.1.10" \
        "mistral_common==1.10.0" \
        "onnx==1.23.2" \
        "onnx-ir==1.1.0" \
        "onnxscript==0.5.7" \
        "Pillow==10.1.0" \
        "pydantic==2.14.2" \
        "pydantic_core==2.50.2" \
        "resampy==0.4.2" \
        "pydantic-extra-types==2.11.2" \
        "typing-inspection==0.4.4"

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
    && python3 -m pip install --no-cache-dir \
        --timeout 300 \
        --retries 5 \
        --no-build-isolation \
        --index-url "${PYPI_INDEX_URL}" \
        "mmcv==2.1.0" \
        "mmdet==3.3.0" \
    && python3 -m pip check

RUN source "${PPU_SDK}/envsetup.sh" >/dev/null \
    && source "${NCCL_HOME}/envsetup.sh" release >/dev/null \
    && python3 -c 'import torch, triton; print("torch", torch.__version__, "triton", triton.__version__, "distributed", torch.distributed.is_available())'

WORKDIR /workspace
CMD ["/bin/bash"]