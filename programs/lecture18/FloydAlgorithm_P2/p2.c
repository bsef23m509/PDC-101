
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

    // Root's complete matrix.
    int *dist = malloc(n * n * sizeof(int));

    // Counts and displacements for distributing complete column blocks.
    int *counts = malloc(p * sizeof(int));
    int *displs = malloc(p * sizeof(int));

    // Counts and displacements for gathering pivot-row portions.
    int *col_counts = malloc(p * sizeof(int));
    int *col_displs = malloc(p * sizeof(int));

    int offset = 0;
    int packed_offset = 0;

    // Calculate each process's column distribution.
    for (int r = 0; r < p; r++)
    {
        int cols = n / p + (r < n % p);

        col_counts[r] = cols;
        col_displs[r] = offset;

        counts[r] = cols * n;
        displs[r] = packed_offset;

        offset += cols;
        packed_offset += cols * n;
    }

    int local_cols = col_counts[rank];
    int start_col = col_displs[rank];

    // Each process stores its columns in row-major format.
    int *local = malloc((size_t)n * local_cols * sizeof(int));

    // Packed matrix is needed only at root.
    int *packed = NULL;

    // Pivot row and pivot column.
    int *row = malloc(n * sizeof(int));
    int *col = malloc(n * sizeof(int));

    // Each process's portion of the pivot row.
    int *local_row = malloc((local_cols > 0 ? local_cols : 1) * sizeof(int));

    if (rank == 0)
    {
        packed = malloc((size_t)n * n * sizeof(int));

        srand(12345);

        // Initialize matrix.
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < n; j++)
            {
                dist[i * n + j] =
                    (i == j) ? 0 : rand() % 20 + 1;
            }
        }

        if (n < 5)
        {
            printf("Initial Matrix:\n");
            printMatrix(n, dist);
        }

        // Pack columns process by process in row-major order.
        for (int r = 0; r < p; r++)
        {
            int cols = col_counts[r];
            int first_col = col_displs[r];

            for (int i = 0; i < n; i++)
            {
                for (int j = 0; j < cols; j++)
                {
                    packed[displs[r] + i * cols + j] =
                        dist[i * n + first_col + j];
                }
            }
        }
    }

    // Distribute column blocks.
    MPI_Scatterv(
        packed, counts, displs, MPI_INT,
        local, counts[rank], MPI_INT,
        0, MPI_COMM_WORLD
    );

    MPI_Barrier(MPI_COMM_WORLD);

    double start = MPI_Wtime();

    // Floyd-Warshall algorithm.
    for (int k = 0; k < n; k++)
    {
        // Step 1: Extract local portion of pivot row.
        for (int j = 0; j < local_cols; j++)
        {
            local_row[j] = local[k * local_cols + j];
        }

        // Step 2: Gather complete pivot row at root.
        MPI_Gatherv(
            local_row, local_cols, MPI_INT,
            row, col_counts, col_displs, MPI_INT,
            0, MPI_COMM_WORLD
        );

        // Step 3: Broadcast complete pivot row.
        MPI_Bcast(row, n, MPI_INT, 0, MPI_COMM_WORLD);

        // Step 4: Find the owner of pivot column k.
        int owner = 0;

        while (k >= col_displs[owner] + col_counts[owner])
        {
            owner++;
        }

        // Step 5: Owner extracts pivot column.
        if (rank == owner)
        {
            int local_k = k - start_col;

            for (int i = 0; i < n; i++)
            {
                col[i] = local[i * local_cols + local_k];
            }
        }

        // Step 6: Broadcast pivot column.
        MPI_Bcast(col, n, MPI_INT, owner, MPI_COMM_WORLD);

        // Step 7: Update locally assigned columns.
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < local_cols; j++)
            {
                int global_j = start_col + j;

                int new_dist = col[i] + row[global_j];

                if (new_dist < local[i * local_cols + j])
                {
                    local[i * local_cols + j] = new_dist;
                }
            }
        }

        // Step 8: Gather updated column blocks at root.
        MPI_Gatherv(
            local, counts[rank], MPI_INT,
            packed, counts, displs, MPI_INT,
            0, MPI_COMM_WORLD
        );

        // Step 9: Reconstruct complete matrix at root.
        if (rank == 0)
        {
            for (int r = 0; r < p; r++)
            {
                int cols = col_counts[r];
                int first_col = col_displs[r];

                for (int i = 0; i < n; i++)
                {
                    for (int j = 0; j < cols; j++)
                    {
                        dist[i * n + first_col + j] =
                            packed[displs[r] + i * cols + j];
                    }
                }
            }
        }

        MPI_Barrier(MPI_COMM_WORLD);
    }

    double end = MPI_Wtime();

    if (rank == 0)
    {
        if (n < 5)
        {
            printf("\nFinal Matrix:\n");
            printMatrix(n, dist);
        }

        printf("\nParallel Column Time: %f seconds\n", end - start);
    }

    free(dist);
    free(counts);
    free(displs);
    free(col_counts);
    free(col_displs);
    free(local);
    free(packed);
    free(row);
    free(col);
    free(local_row);

    MPI_Finalize();

    return 0;
}

