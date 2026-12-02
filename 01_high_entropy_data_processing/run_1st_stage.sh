#!/bin/bash
set -eu

echo "Start time (KST): $(TZ=Asia/Seoul date '+%Y-%m-%d %H:%M:%S KST')"
echo ""

# Target: mAP >= 55%
python retrieval.py --HYPERGRAPH_PROPAGATION 0

echo ""
echo "End time (KST): $(TZ=Asia/Seoul date '+%Y-%m-%d %H:%M:%S KST')"
