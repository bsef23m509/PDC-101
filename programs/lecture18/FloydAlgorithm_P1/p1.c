
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

#define INF 999999

void printMatrix(int n, int *dist)
{
    for (int i = 0; i < n; i++)
    {
        for (int j = 0; j < n; j++)
            printf("%3d ", dist[i * n + j]);

        printf("\n");
    }
}

int main(int argc, char *argv[])
{
    MPI_Init(&argc, &argv);

    int rank, p;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);

    if (argc != 2)
    {
        if (rank == 0)
            printf("Usage: mpirun -np <p> ./p <n>\n");

        MPI_Finalize();
        return 1;
    }

    int n = atoi(argv[1]);

    if (n <= 0)
    {
        if (rank == 0)
            printf("n must be greater than 0\n");

        MPI_Finalize();
        return 1;
    }

    int *dist = malloc(n * n * sizeof(int));

    int *counts = malloc(p * sizeof(int));
    int *displs = malloc(p * sizeof(int));

    int offset = 0;

    for (int r = 0; r < p; r++)
    {
        int rows = n / p + (r < n % p);

        counts[r] = rows * n;
        displs[r] = offset;

        offset += counts[r];
    }

    int local_rows = counts[rank] / n;
    int start_row = displs[rank] / n;

    int *local = malloc(local_rows * n * sizeof(int));

    int *row = malloc(n * sizeof(int));
    int *col = malloc(n * sizeof(int));

    if (rank == 0)
    {
        srand(12345);

        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < n; j++)
            {
                dist[i * n + j] =
                    (i == j) ? 0 : rand() % 20 + 1;
            }
        }

        if (n < 7)
        {
            printf("Initial Matrix:\n");
            printMatrix(n, dist);
        }
    }

    MPI_Scatterv(
        dist, counts, displs, MPI_INT,
        local, counts[rank], MPI_INT,
        0, MPI_COMM_WORLD
    );

    MPI_Barrier(MPI_COMM_WORLD);

    double start = MPI_Wtime();

    for (int k = 0; k < n; k++)
    {
        if (rank == 0)
        {
            for (int j = 0; j < n; j++)
                row[j] = dist[k * n + j];

            for (int i = 0; i < n; i++)
                col[i] = dist[i * n + k];
        }

        MPI_Bcast(row, n, MPI_INT, 0, MPI_COMM_WORLD);
        MPI_Bcast(col, n, MPI_INT, 0, MPI_COMM_WORLD);

        for (int i = 0; i < local_rows; i++)
        {
            int global_i = start_row + i;

            for (int j = 0; j < n; j++)
            {
                int new_dist = col[global_i] + row[j];

                if (new_dist < local[i * n + j])
                    local[i * n + j] = new_dist;
            }
        }

        MPI_Gatherv(
            local, counts[rank], MPI_INT,
            dist, counts, displs, MPI_INT,
            0, MPI_COMM_WORLD
        );

        MPI_Barrier(MPI_COMM_WORLD);
    }

    double end = MPI_Wtime();

    if (rank == 0)
    {
        if (n < 7)
        {
            printf("\nFinal Matrix:\n");
            printMatrix(n, dist);
        }

        printf("\nParallel Row Time: %f seconds\n", end - start);
    }

    free(dist);
    free(counts);
    free(displs);
    free(local);
    free(row);
    free(col);

    MPI_Finalize();

    return 0;
}
