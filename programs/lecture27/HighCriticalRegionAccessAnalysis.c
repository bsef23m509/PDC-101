#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

int main(int argc, char *argv[]) {
    int n = argc > 1 ? atoi(argv[1]) : 1000000;

    if (n <= 0)
        return 1;

    int *arr = malloc(n * sizeof(int));
    if (arr == NULL)
        return 1;

    srand(42);

    for (int i = 0; i < n; i++)
        arr[i] = rand() % 1000 + 1;

    long long sum = 0;
    int count = 0;
    double start, ts, tc, ta, tr;

    // Sequential
    start = omp_get_wtime();

    for (int i = 0; i < n; i++) {
        if (arr[i] <= 900) {
            sum += arr[i];
            count++;
        }
    }

    ts = omp_get_wtime() - start;

    printf("Sequential: Sum = %lld, Count = %d, Time = %f\n",
           sum, count, ts);

    // Critical
    sum = 0;
    count = 0;
    start = omp_get_wtime();

    #pragma omp parallel for schedule(static) shared(arr, sum, count, n)
    for (int i = 0; i < n; i++) {
        // high occuring condition
        if (arr[i] <= 900) {

            #pragma omp critical(sum_lock)
            sum += arr[i];

            #pragma omp critical(count_lock)
            count++;
        }
    }

    tc = omp_get_wtime() - start;

    printf("Critical:   Sum = %lld, Count = %d, Time = %f\n",
           sum, count, tc);

    // Atomic
    sum = 0;
    count = 0;
    start = omp_get_wtime();

    #pragma omp parallel for schedule(static) shared(arr, sum, count, n)
    for (int i = 0; i < n; i++) {
        // high occuring condition
        if (arr[i] <= 900) {

            #pragma omp atomic
            sum += arr[i];

            #pragma omp atomic
            count++;
        }
    }

    ta = omp_get_wtime() - start;

    printf("Atomic:     Sum = %lld, Count = %d, Time = %f\n",
           sum, count, ta);

    // Reduction
    sum = 0;
    count = 0;
    start = omp_get_wtime();

    #pragma omp parallel for schedule(static) reduction(+:sum, count)
    for (int i = 0; i < n; i++) {
        // high occuring condition
        if (arr[i] <= 900) {
            sum += arr[i];
            count++;
        }
    }

    tr = omp_get_wtime() - start;

    printf("Reduction:  Sum = %lld, Count = %d, Time = %f\n",
           sum, count, tr);

    printf("\nSpeedups:\n");
    printf("Critical:  %.4fx\n", ts / tc);
    printf("Atomic:    %.4fx\n", ts / ta);
    printf("Reduction: %.4fx\n", ts / tr);

    free(arr);
    return 0;
}