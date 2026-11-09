#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define MIN(a, b) ((a) < (b) ? (a) : (b))

int main(int argc, char *argv[]) {

    /* Command-line arguments */
    if (argc != 3) {
        fprintf(stderr, "Usage: %s n w\n", argv[0]);
        return 1;
    }
    int n = atoi(argv[1]);
    int p;
    int w = atoi(argv[2]);

    /* MPI init */
    MPI_Init(&argc, &argv);

    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);

    if (n < 1 || p < 1 || w < 1 || w >= n) {
        if (rank == 0)
            fprintf(stderr, "Error: need n >= 1, p >= 1, 1 <= w < n.\n");
        MPI_Finalize();
        return 1;
    }

    int m = n - w + 1;
    int q = n / p;
    int r = n % p;

    int mid = (w - 1) / 2;     /* left-middle offset inside a window (V2) */

    int *counts    = malloc(p * sizeof(int));
    int *displs    = malloc(p * sizeof(int));
    int *extCounts = malloc(p * sizeof(int));
    int *extDispls = malloc(p * sizeof(int));
    int *outCounts = malloc(p * sizeof(int));
    int *outDispls = malloc(p * sizeof(int));

    for (int i = 0; i < p; i++) {

        /* Original block */
        counts[i] = q + (i < r ? 1 : 0);
        displs[i] = i * q + (i < r ? i : r);

        /* Windows whose starting index falls inside this block */
        int start        = displs[i];
        int end          = displs[i] + counts[i];
        int localWindows = MAX(0, MIN(end, m) - start);

        /* Extended block */
        extDispls[i] = displs[i];
        if (localWindows > 0)
            extCounts[i] = MAX(counts[i], localWindows + w - 1);
        else
            extCounts[i] = counts[i];

        /* Gather metadata */
        outCounts[i] = localWindows;
        outDispls[i] = displs[i] + mid;     /* V2 – left-middle index of window */
    }

    /* Root: generate input, initialise output */
    double *globalArr = NULL;
    double *globalOut = NULL;

    if (rank == 0) {
        globalArr = malloc(n * sizeof(double));
        for (int i = 0; i < n; i++)
            globalArr[i] = (i + 1) * 2.0;

        globalOut = malloc(n * sizeof(double));
        for (int i = 0; i < n; i++)
            globalOut[i] = -1.0;

    }

    /* Scatter extended blocks */
    int myExtCount = extCounts[rank];
    double *localArr = malloc(MAX(myExtCount, 1) * sizeof(double));

    MPI_Scatterv(globalArr, extCounts, extDispls, MPI_DOUBLE,
                 localArr,  myExtCount,            MPI_DOUBLE,
                 0, MPI_COMM_WORLD);

    /* Local computation */
    int myCount    = counts[rank];
    int myOutCount = outCounts[rank];

    double *localOut = calloc(MAX(myCount, 1), sizeof(double));

    for (int i = 0; i < myCount; i++) {
        int globalIndex = displs[rank] + i;
        if (globalIndex + w <= n) {
            double sum = 0.0;
            for (int j = 0; j < w; j++)
                sum += localArr[i + j];
            localOut[i] = sum / w;
        }
    }

    /* Gather results */
    MPI_Gatherv(localOut,  myOutCount, MPI_DOUBLE,
                globalOut, outCounts, outDispls, MPI_DOUBLE,
                0, MPI_COMM_WORLD);

    /* Print */
    if (rank == 0) {
        printf("Output: ");
        for (int i = 0; i < n; i++) printf("%.4f ", globalOut[i]);
        printf("\n");
        free(globalArr);
        free(globalOut);
    }

    /* Cleanup */
    free(counts); free(displs);
    free(extCounts); free(extDispls);
    free(outCounts); free(outDispls);
    free(localArr);
    free(localOut);

    MPI_Finalize();
    return 0;
}
