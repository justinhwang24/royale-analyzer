#!/usr/bin/env bash
# Download one shard (14 MB, 5,000 anonymised replays) of the public IL_Replay_1115 research dataset and verify its SHA-256.
set -euo pipefail
cd "$(dirname "$0")/.."
D=data/datasets/il1115; mkdir -p $D
curl -fL -o $D/part-000000.parquet https://huggingface.co/datasets/A1A2CV3/IL_Replay_1115/resolve/main/replays/part-000000.parquet
want=$(curl -fsL https://huggingface.co/datasets/A1A2CV3/IL_Replay_1115/raw/main/SHA256SUMS | awk '$2=="replays/part-000000.parquet"{print $1}')
got=$(shasum -a 256 $D/part-000000.parquet | awk '{print $1}')
[ "$want" = "$got" ] && echo "checksum ok" || { echo "CHECKSUM MISMATCH"; exit 1; }
echo "import in the UI (Replays > import parquet): $PWD/$D/part-000000.parquet"
