
#!/bin/bash

# MPI benchmark: p1 vs p2
# 10 process counts x 10 array sizes x 2 programs = 200 runs

RESULTS_FILE="benchmark_50_results.csv"
LOG_FILE="benchmark_50.log"
SEED=12345

# Run from the directory containing p1 and p2
cd "$(dirname "$0")" || exit 1

# Create a fresh results file with headers
echo "program,n,p,sequential,parallel_computation,communication,total" > "$RESULTS_FILE"
: > "$LOG_FILE"

export RESULTS_FILE

# 10 array sizes: 1M to 500M
sizes=(
    1000000
    5000000
    10000000
    25000000
    50000000
    100000000
    150000000
    250000000
    350000000
    500000000
)

total_runs=0
failed_runs=0

for p in 50; do
    for n in "${sizes[@]}"; do
        for program in p1 p2; do

            total_runs=$((total_runs + 1))

            echo "[$total_runs/40] $program | Processes=$p | N=$n"

            if mpirun -np "$p" "./$program" "$n" "$SEED" \
                >> "$LOG_FILE" 2>&1; then
                echo "  Completed"
            else
                echo "  FAILED (see $LOG_FILE)"
                failed_runs=$((failed_runs + 1))
            fi

        done
    done
done

echo
echo "Benchmark finished."
echo "Total runs attempted: $total_runs"
echo "Failed runs: $failed_runs"
echo "Results: $RESULTS_FILE"
echo "Full output log: $LOG_FILE"
