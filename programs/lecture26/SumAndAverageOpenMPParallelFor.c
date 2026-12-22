#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char* argv[]) {
    int n = argc >= 2 ? atoi(argv[1]) : 100;

    int p = omp_get_max_threads();
    int* arr = malloc(n * sizeof(int));
    long long* sums = calloc(p, sizeof(long long));

    srand(42);

    int i, tid;

    for (i = 0; i < n; i++) {
        arr[i] = rand() % 100;
    }

    long long seq_sum = 0;
    long long par_sum = 0;

    // Sequential sum and average
    double start = omp_get_wtime();

    for (i = 0; i < n; i++) {
        seq_sum += arr[i];
    }

    double seq_avg = (double)seq_sum / n;
    double seq_time = omp_get_wtime() - start;

    // Parallel sum and average
    start = omp_get_wtime();

    #pragma omp parallel for shared(arr, n, sums) private(i, tid)
    for (i = 0; i < n; i++) {
        tid = omp_get_thread_num();

        sums[tid] += arr[i];
    }

    // Combine partial sums
    for (i = 0; i < p; i++) {
        par_sum += sums[i];
    }

    double par_avg = (double)par_sum / n;
    double par_time = omp_get_wtime() - start;

    printf("Array Size: %d\n", n);

    printf("\nSequential Sum: %lld\n", seq_sum);
    printf("Sequential Average: %.4f\n", seq_avg);
    printf("Sequential Time: %.9f s\n", seq_time);

    printf("\nParallel Sum: %lld\n", par_sum);
    printf("Parallel Average: %.4f\n", par_avg);
    printf("Parallel Time: %.9f s\n", par_time);

    printf("\nSpeedup: %.4f\n", seq_time / par_time);

    free(arr);
    free(sums);

    return 0;
}