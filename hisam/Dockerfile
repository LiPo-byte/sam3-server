ARG BASE_IMAGE=sam3-base:torch2.11-cu128
FROM ${BASE_IMAGE}

ARG PIP_INDEX_URL=https://pypi.org/simple
ARG HISAM_COMMIT=69009434d4dba5541f228d8f5acb0754c333d417
ARG HISAM_ARCHIVE_URL=https://github.com/ymy-k/Hi-SAM/archive/${HISAM_COMMIT}.tar.gz

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/opt/hisam

RUN apt-get update \
 && apt-get install -y --no-install-recommends libglib2.0-0 curl \
 && rm -rf /var/lib/apt/lists/*

# torch comes from the base image; pin it so no requirement can upgrade or downgrade it
COPY requirements.txt /tmp/requirements.txt
RUN pip freeze | grep -iE '^(torch|torchvision|triton|nvidia-)' > /tmp/torch-constraints.txt \
 && pip install -r /tmp/requirements.txt -c /tmp/torch-constraints.txt -i ${PIP_INDEX_URL}

# Hi-SAM is not a pip package; inference only needs its hi_sam/ source tree
RUN mkdir -p /opt/hisam \
 && curl -fsSL "${HISAM_ARCHIVE_URL}" | tar -xz -C /opt/hisam --strip-components=1 "Hi-SAM-${HISAM_COMMIT}/hi_sam" \
 && python -c "from hi_sam.modeling.build import model_registry; from hi_sam.modeling.predictor import SamPredictor"

WORKDIR /srv
COPY app ./app

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
