
#!/bin/bash

set -e

# ==================================================
# CONFIGURATION
# ==================================================

P_POWER=16
ROOT_V2=1

P_NONPOWER=15
ROOT_V3=2

# ==================================================
# HELPER FUNCTIONS
# ==================================================

# Custom MPI implementation: V1 (root = 0)
run_custom_v1() {
    local folder=$1

    echo "Running $folder"

    mpirun -np "$P_POWER" "./$folder/p" \
        > "./$folder/output.txt"
}

# Custom MPI implementation: V2 (arbitrary root)
run_custom_v2() {
    local folder=$1

    echo "Running $folder"

    mpirun -np "$P_POWER" "./$folder/p" "$ROOT_V2" \
        > "./$folder/output.txt"
}

# Custom MPI implementation: V3 (non-power-of-two)
run_custom_v3() {
    local folder=$1

    echo "Running $folder"

    mpirun -np "$P_NONPOWER" "./$folder/p" "$ROOT_V3" \
        > "./$folder/output.txt"
}

# Pair programs: p and root are command-line arguments
run_pairs_v1() {
    local folder=$1

    echo "Running $folder"

    "./$folder/p" "$P_POWER" 0 \
        > "./$folder/output.txt"
}

run_pairs_v2() {
    local folder=$1

    echo "Running $folder"

    "./$folder/p" "$P_POWER" "$ROOT_V2" \
        > "./$folder/output.txt"
}

run_pairs_v3() {
    local folder=$1

    echo "Running $folder"

    "./$folder/p" "$P_NONPOWER" "$ROOT_V3" \
        > "./$folder/output.txt"
}

# Performance comparison: no arguments
run_comparison() {
    local folder=$1

    echo "Running $folder"

    "./$folder/p" \
        > "./$folder/output.txt"
}

# ==================================================
# 1. 2D SQUARE MESH BROADCAST
# ==================================================

echo "========== 2D MESH BROADCAST =========="

run_custom_v1 CustomBroadcast2dSquareMesh/CustomMeshBroadcastV1_PowerOfTwoRoot0
run_custom_v2 CustomBroadcast2dSquareMesh/CustomMeshBroadcastV2_PowerOfTwoArbitraryRoot
run_custom_v3 CustomBroadcast2dSquareMesh/CustomMeshBroadcastV3_NonPowerOfTwoArbitraryRoot

run_pairs_v1 CustomBroadcast2dSquareMesh/BroadcastPairsV1_PowerOfTwoRoot0
run_pairs_v2 CustomBroadcast2dSquareMesh/BroadcastPairsV2_PowerOfTwoArbitraryRoot
run_pairs_v3 CustomBroadcast2dSquareMesh/BroadcastPairsV3_NonPowerOfTwoArbitraryRoot

run_comparison CustomBroadcast2dSquareMesh/MeshBroadcastPerformanceComparison


# ==================================================
# 2. HYPERCUBE BROADCAST
# ==================================================

echo "========== HYPERCUBE BROADCAST =========="

run_custom_v1 CustomBroadcastHypercube/CustomHypercubeBroadcastV1_PowerOfTwoRoot0
run_custom_v2 CustomBroadcastHypercube/CustomHypercubeBroadcastV2_PowerOfTwoArbitraryRoot
run_custom_v3 CustomBroadcastHypercube/CustomHypercubeBroadcastV3_NonPowerOfTwoArbitraryRoot

run_pairs_v1 CustomBroadcastHypercube/BroadcastPairsV1_PowerOfTwoRoot0
run_pairs_v2 CustomBroadcastHypercube/BroadcastPairsV2_PowerOfTwoArbitraryRoot
run_pairs_v3 CustomBroadcastHypercube/BroadcastPairsV3_NonPowerOfTwoArbitraryRoot

run_comparison CustomBroadcastHypercube/HypercubeBroadcastPerformanceComparison


# ==================================================
# 3. GATHER
# ==================================================

echo "========== GATHER =========="

run_custom_v1 CustomGather/CustomGatherV1_PowerOfTwoRoot0
run_custom_v2 CustomGather/CustomGatherV2_PowerOfTwoArbitraryRoot
run_custom_v3 CustomGather/CustomGatherV3_NonPowerOfTwoArbitraryRoot

run_pairs_v1 CustomGather/GatherPairsV1_PowerOfTwoRoot0
run_pairs_v2 CustomGather/GatherPairsV2_PowerOfTwoArbitraryRoot
run_pairs_v3 CustomGather/GatherPairsV3_NonPowerOfTwoArbitraryRoot

run_comparison CustomGather/GatherPerformanceComparison


# ==================================================
# 4. GATHERV
# ==================================================

echo "========== GATHERV =========="

run_custom_v1 CustomGatherv/CustomGathervV1_PowerOfTwoRoot0
run_custom_v2 CustomGatherv/CustomGathervV2_PowerOfTwoArbitraryRoot
run_custom_v3 CustomGatherv/CustomGathervV3_NonPowerOfTwoArbitraryRoot

run_pairs_v1 CustomGatherv/GathervPairsV1_PowerOfTwoRoot0
run_pairs_v2 CustomGatherv/GathervPairsV2_PowerOfTwoArbitraryRoot
run_pairs_v3 CustomGatherv/GathervPairsV3_NonPowerOfTwoArbitraryRoot

run_comparison CustomGatherv/GathervPerformanceComparison


# ==================================================
# 5. REDUCE
# ==================================================

echo "========== REDUCE =========="

run_custom_v1 CustomReduce/CustomReduceV1_PowerOfTwoRoot0
run_custom_v2 CustomReduce/CustomReduceV2_PowerOfTwoArbitraryRoot
run_custom_v3 CustomReduce/CustomReduceV3_NonPowerOfTwoArbitraryRoot

run_pairs_v1 CustomReduce/ReducePairsV1_PowerOfTwoRoot0
run_pairs_v2 CustomReduce/ReducePairsV2_PowerOfTwoArbitraryRoot
run_pairs_v3 CustomReduce/ReducePairsV3_NonPowerOfTwoArbitraryRoot

run_comparison CustomReduce/ReducePerformanceComparison


# ==================================================
# 6. SCATTER
# ==================================================

echo "========== SCATTER =========="

run_custom_v1 CustomScatter/CustomScatterV1_PowerOfTwoRoot0
run_custom_v2 CustomScatter/CustomScatterV2_PowerOfTwoArbitraryRoot
run_custom_v3 CustomScatter/CustomScatterV3_NonPowerOfTwoArbitraryRoot

run_pairs_v1 CustomScatter/ScatterPairsV1_PowerOfTwoRoot0
run_pairs_v2 CustomScatter/ScatterPairsV2_PowerOfTwoArbitraryRoot
run_pairs_v3 CustomScatter/ScatterPairsV3_NonPowerOfTwoArbitraryRoot

run_comparison CustomScatter/ScatterPerformanceComparison


# ==================================================
# 7. SCATTERV
# ==================================================

echo "========== SCATTERV =========="

run_custom_v1 CustomScatterv/CustomScattervV1_PowerOfTwoRoot0
run_custom_v2 CustomScatterv/CustomScattervV2_PowerOfTwoArbitraryRoot
run_custom_v3 CustomScatterv/CustomScattervV3_NonPowerOfTwoArbitraryRoot

run_pairs_v1 CustomScatterv/ScattervPairsV1_PowerOfTwoRoot0
run_pairs_v2 CustomScatterv/ScattervPairsV2_PowerOfTwoArbitraryRoot
run_pairs_v3 CustomScatterv/ScattervPairsV3_NonPowerOfTwoArbitraryRoot

run_comparison CustomScatterv/ScattervPerformanceComparison


# ==================================================
# COMPLETED
# ==================================================

echo ""
echo "=========================================="
echo " ALL PROGRAMS EXECUTED SUCCESSFULLY"
echo "=========================================="
