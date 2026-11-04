/*
 * MatrixTranspose_Serial.c
 * Serial matrix transpose: B[j][i] = A[i][j]
 * Provides the sequential baseline time ts.
 *
 * Compile: gcc MatrixTranspose_Serial.c -o MatrixTranspose_Serial
 * Run:     ./MatrixTranspose_Serial <N>
 */

#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static void print_matrix(const int *M, int N, const char *label)
{
    printf("%s (%dx%d):\n", label, N, N);
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) printf("%4d", M[i * N + j]);
        printf("\n");
    }
    printf("\n");
}

int main(int argc, char *argv[])
{
    if (argc < 2) {
        printf("Usage: %s <N>\n", argv[0]);
        return 1;
    }

    int N = atoi(argv[1]);
    if (N <= 0) {
        printf("Error: N must be positive.\n");
        return 1;
    }

    int *A = malloc(N * N * sizeof(int));
    int *B = malloc(N * N * sizeof(int));
    if (!A || !B) {
        printf("Error: malloc failed.\n");
        free(A); free(B);
        return 1;
    }

    /* Initialize: A[i][j] = i*N + j + 1 */
    for (int i = 0; i < N * N; i++)
        A[i] = i + 1;

    if (N <= 16)
        print_matrix(A, N, "Original matrix");

    /* Time only the transpose; exclude init and printing */
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            B[j * N + i] = A[i * N + j];

    clock_gettime(CLOCK_MONOTONIC, &t1);

    double ts = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9;

    if (N <= 16)
        print_matrix(B, N, "Transposed matrix");

    printf("Matrix Size: %dx%d\n", N, N);
    printf("Sequential Execution Time (ts): %.9f s\n\n", ts);

    FILE *csv = fopen("../results.csv", "a");
    if (csv) {
        fprintf(csv, "MatrixTranspose_Serial,%d,1,%.9f,,,,,,,,,\n", N, ts);
        fclose(csv);
    }

    free(A);
    free(B);
    return 0;
}
