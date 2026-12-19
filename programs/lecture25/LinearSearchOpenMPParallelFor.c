#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char* argv[]) {
    int n = argc >= 2 ? atoi(argv[1]) : 100;
    int key = argc >= 3 ? atoi(argv[2]) : 49;

    int p = omp_get_max_threads();
    int* arr = malloc(n * sizeof(int));
    int* counts = calloc(p, sizeof(int));

    srand(42);

    int i, tid;

    for (i = 0; i < n; i++) {
        arr[i] = rand() % 100;
    }

    int seq_count = 0;
    int par_count = 0;

    // Sequential linear search
    double start = omp_get_wtime();

    for (i = 0; i < n; i++) {
        if (arr[i] == key)
            seq_count++;
    }

    double seq_time = omp_get_wtime() - start;

    // Parallel linear search
    start = omp_get_wtime();

    #pragma omp parallel for shared(arr, n, key, counts) private(i, tid)
    for (i = 0; i < n; i++) {
        tid = omp_get_thread_num();

        if (arr[i] == key)
            counts[tid]++;
    }

    // Combine partial counts
    for (i = 0; i < p; i++) {
        par_count += counts[i];
    }

    double par_time = omp_get_wtime() - start;

    printf("Array Size: %d\n", n);
    printf("Key: %d\n", key);

    printf("\nSequential Count: %d\n", seq_count);
    printf("Sequential Time: %.9f s\n", seq_time);

    printf("\nParallel Count: %d\n", par_count);
    printf("Parallel Time: %.9f s\n", par_time);

    printf("\nSpeedup: %.4f\n", seq_time / par_time);

    free(arr);
    free(counts);

    return 0;
}