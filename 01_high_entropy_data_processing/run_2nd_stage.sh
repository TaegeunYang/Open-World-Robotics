#!/bin/bash
set -eu

echo "Start time (KST): $(TZ=Asia/Seoul date '+%Y-%m-%d %H:%M:%S KST')"
echo ""

# Target: mAP >= 58%
python retrieval.py --HYPERGRAPH_PROPAGATION 1 --HOP 1

echo ""
echo "End time (KST): $(TZ=Asia/Seoul date '+%Y-%m-%d %H:%M:%S KST')"
