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
            printf("Usage: mpirun -np <p> ./pis <n>\n");
        MPI_Finalize();
        return 1;
    }

    int base = n / p;
    int extra = n % p;
    int count = base + (rank < extra);
    int offset = rank * base + (rank < extra ? rank : extra);
    int block_end = offset + count;
    int *array = NULL, *counts = NULL, *displs = NULL;
    int *local = malloc((base + (extra > 0)) * sizeof(int));
    if (local == NULL)
        MPI_Abort(MPI_COMM_WORLD, 1);

    if (rank == 0)
    {
        array = malloc(n * sizeof(int));
        counts = malloc(p * sizeof(int));
        displs = malloc(p * sizeof(int));
        if (array == NULL || counts == NULL || displs == NULL)
            MPI_Abort(MPI_COMM_WORLD, 1);

        int start = 0;
        for (int r = 0; r < p; r++)
        {
            counts[r] = base + (r < extra);
            displs[r] = start;
            start += counts[r];
        }

        srand(12345);
        for (int i = 0; i < n; i++)
            array[i] = rand() % 100;

        if (n <= 20)
        {
            printf("Initial array:");
            for (int i = 0; i < n; i++)
                printf(" %d", array[i]);
            printf("\n");
        }
    }
    MPI_Scatterv(array, counts, displs, MPI_INT,
                 local, count, MPI_INT, 0, MPI_COMM_WORLD);

    double communication = 0;
    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();
    int owner = 0;
    int owner_end = base + (extra > 0);
    for (int i = 1; i < n; i++)
    {
        if (i == owner_end)
        {
            owner++;
            owner_end += base + (owner < extra);
        }

        int key = 0;
        if (rank == owner)
            key = local[i - offset];
        double time = MPI_Wtime();
        MPI_Bcast(&key, 1, MPI_INT, owner, MPI_COMM_WORLD);
        communication += MPI_Wtime() - time;

        // Count the part of this block's sorted prefix that is <= key.
        int before = 0;
        while (before < count && offset + before < i && local[before] <= key)
            before++;

        int insertion;
        time = MPI_Wtime();
        MPI_Allreduce(&before, &insertion, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        communication += MPI_Wtime() - time;

        if (insertion == i || i < offset || insertion >= block_end)
            continue;

        // The first shifted slot gets the key or the previous block's tail.
        int send_to = block_end <= i ? rank + 1 : MPI_PROC_NULL;
        int recv_from = insertion < offset ? rank - 1 : MPI_PROC_NULL;
        int incoming = key;
        if (send_to != MPI_PROC_NULL || recv_from != MPI_PROC_NULL)
        {
            time = MPI_Wtime();
            MPI_Sendrecv(&local[count - 1], 1, MPI_INT, send_to, 0,
                         &incoming, 1, MPI_INT, recv_from, 0,
                         MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            communication += MPI_Wtime() - time;
        }

        int first = insertion > offset ? insertion - offset : 0;
        int last = i < block_end ? i - offset : count - 1;
        for (int j = last; j > first; j--)
            local[j] = local[j - 1];
        local[first] = incoming;
    }

    double time = MPI_Wtime();
    MPI_Gatherv(local, count, MPI_INT, array, counts, displs, MPI_INT,
                0, MPI_COMM_WORLD);
    double end = MPI_Wtime();
    communication += end - time;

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

        printf("Parallel execution time: %.9f seconds\n", end - start - communication);
        printf("Communication time: %.9f seconds\n", communication);
        printf("Total MPI time: %.9f seconds\n", end - start);
    }

    free(array);
    free(counts);
    free(displs);
    free(local);
    MPI_Finalize();
    return 0;
}
