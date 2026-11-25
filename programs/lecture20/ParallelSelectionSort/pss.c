#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

int main(int argc, char *argv[])
{
    MPI_Init(&argc, &argv);

    int rank, p;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);

    int n = argc == 2 ? atoi(argv[1]) : 0;
    if (n <= 0)
    {
        if (rank == 0)
            printf("Usage: mpirun -np <p> ./pss <n>\n");
        MPI_Finalize();
        return 1;
    }

    int *array = NULL, *counts = NULL, *displs = NULL;
    int *local = malloc((n / p + (n % p != 0)) * sizeof(int));
    if (local == NULL)
        MPI_Abort(MPI_COMM_WORLD, 1);

    if (rank == 0)
    {
        array = malloc(n * sizeof(int));
        counts = malloc(p * sizeof(int));
        displs = malloc(p * sizeof(int));
        if (array == NULL || counts == NULL || displs == NULL)
            MPI_Abort(MPI_COMM_WORLD, 1);

        srand(12345);
        for (int i = 0; i < n; i++)
            array[i] = rand() % 100;
    }

    double sequential = 0, parallel = 0, communication = 0;
    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();

    for (int i = 0; i < n - 1; i++)
    {
        int remaining = n - i;
        int base = remaining / p;
        int extra = remaining % p;
        int count = base + (rank < extra);
        int local_start = i + rank * base + (rank < extra ? rank : extra);
        double time = MPI_Wtime();
        if (rank == 0)
        {
            int offset = i;
            for (int r = 0; r < p; r++)
            {
                counts[r] = base + (r < extra);
                displs[r] = offset;
                offset += counts[r];
            }
            sequential += MPI_Wtime() - time;
        }

        time = MPI_Wtime();
        MPI_Scatterv(array, counts, displs, MPI_INT,
                     local, count, MPI_INT, 0, MPI_COMM_WORLD);
        communication += MPI_Wtime() - time;

        time = MPI_Wtime();
        int minimum[2] = {INT_MAX, INT_MAX};
        if (count > 0)
        {
            minimum[0] = local[0];
            minimum[1] = local_start;
        }
        for (int j = 1; j < count; j++)
        {
            if (local[j] < minimum[0])
            {
                minimum[0] = local[j];
                minimum[1] = local_start + j;
            }
        }
        parallel += MPI_Wtime() - time;

        time = MPI_Wtime();
        int winner[2];
        MPI_Reduce(minimum, winner, 1, MPI_2INT, MPI_MINLOC, 0, MPI_COMM_WORLD);
        communication += MPI_Wtime() - time;

        if (rank == 0)
        {
            time = MPI_Wtime();
            int min = winner[1];
            int temp = array[i];
            array[i] = array[min];
            array[min] = temp;
            sequential += MPI_Wtime() - time;
        }
    }

    double end = MPI_Wtime();
    if (rank == 0)
    {
        for (int i = 1; i < n; i++)
        {
            if (array[i - 1] > array[i])
            {
                fprintf(stderr, "Sorting failed.\n");
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
        }

        if (n <= 20)
        {
            printf("Sorted array:");
            for (int i = 0; i < n; i++)
                printf(" %d", array[i]);
            printf("\n");
        }

        printf("Sequential execution time: %.9f seconds\n", sequential);
        printf("Parallel execution time: %.9f seconds\n", parallel);
        printf("Communication time: %.9f seconds\n", communication);
        printf("Total MPI time: %.9f seconds\n", end - start);
        if (sequential + parallel > 0)
            printf("Communication/computation: %.6f\n",
                   communication / (sequential + parallel));
    }

    free(array);
    free(counts);
    free(displs);
    free(local);
    MPI_Finalize();
    return 0;
}
