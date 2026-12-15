#!/bin/sh
# Run the image with the models, data and index mounted read-only.
#   docker/run.sh selftest   # with --network none: proves the service works offline
#   docker/run.sh serve      # web UI on http://127.0.0.1:8000 (port published on localhost only)
set -e
cd "$(dirname "$0")/.."
MOUNTS="-v $PWD/models:/models:ro -v $PWD/data:/app/data:ro
        -v $PWD/outputs/emb_bge-small_hdr.npy:/app/index/emb_bge-small_hdr.npy:ro
        -v ${HF_HOME:-$HOME/.cache/huggingface}:/hf:ro"
IMAGE=${IMAGE:-airgap-rag}
case "${1:-serve}" in
  selftest) exec docker run --rm --network none $MOUNTS "$IMAGE" selftest ;;
  serve)    exec docker run --rm -p 127.0.0.1:8000:8000 $MOUNTS "$IMAGE" serve ;;
  *) echo "usage: $0 selftest|serve" >&2; exit 2 ;;
esac
