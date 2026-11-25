#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>

static int block_start(int rank, int base, int extra)
{
    return rank * base + (rank < extra ? rank : extra);
}

static void merge(const int *left, int left_count, const int *right,
                  int right_count, int *result)
{
    int i = 0, j = 0, k = 0;
    while (i < left_count && j < right_count)
    {
        if (left[i] <= right[j])
            result[k++] = left[i++];
        else
            result[k++] = right[j++];
    }
    while (i < left_count)
        result[k++] = left[i++];
    while (j < right_count)
        result[k++] = right[j++];
}

static void merge_sort(int *array, int count, int *temp)
{
    if (count < 2)
        return;

    int mid = count / 2;
    merge_sort(array, mid, temp);
    merge_sort(array + mid, count - mid, temp);
    merge(array, mid, array + mid, count - mid, temp);
    memcpy(array, temp, count * sizeof(int));
}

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
            printf("Usage: mpirun -np <p> ./pms <n>\n");
        MPI_Finalize();
        return 1;
    }

    int base = n / p;
    int extra = n % p;
    int count = base + (rank < extra);
    int *array = NULL, *counts = NULL, *displs = NULL;
    int *local = malloc((count > 0 ? count : 1) * sizeof(int));
    if (local == NULL)
        MPI_Abort(MPI_COMM_WORLD, 1);

    if (rank == 0)
    {
        array = malloc(n * sizeof(int));
        counts = malloc(p * sizeof(int));
        displs = malloc(p * sizeof(int));
        if (array == NULL || counts == NULL || displs == NULL)
            MPI_Abort(MPI_COMM_WORLD, 1);

        for (int r = 0; r < p; r++)
        {
            counts[r] = base + (r < extra);
            displs[r] = block_start(r, base, extra);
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

    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();
    MPI_Scatterv(array, counts, displs, MPI_INT,
                 local, count, MPI_INT, 0, MPI_COMM_WORLD);
    double communication = MPI_Wtime() - start;
    free(array);
    free(counts);
    free(displs);

    if (count > 1)
    {
        int *temp = malloc(count * sizeof(int));
        if (temp == NULL)
            MPI_Abort(MPI_COMM_WORLD, 1);
        merge_sort(local, count, temp);
        free(temp);
    }

    int active = n < p ? n : p;
    for (unsigned int step = 1; rank < active && step < (unsigned int)active; step *= 2)
    {
        int partner = rank ^ (int)step;
        if (partner < rank)
        {
            MPI_Send(local, count, MPI_INT, partner, 0, MPI_COMM_WORLD);
            break;
        }
        if (partner >= active)
            continue;

        // The partner holds up to step consecutive blocks, starting at its rank.
        int blocks = active - partner;
        if (blocks > (int)step)
            blocks = (int)step;
        int incoming_count = block_start(partner + blocks, base, extra) -
                             block_start(partner, base, extra);
        int *incoming = malloc(incoming_count * sizeof(int));
        int *merged = malloc((count + incoming_count) * sizeof(int));
        if (incoming == NULL || merged == NULL)
            MPI_Abort(MPI_COMM_WORLD, 1);

        double time = MPI_Wtime();
        MPI_Recv(incoming, incoming_count, MPI_INT, partner, 0,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        communication += MPI_Wtime() - time;

        merge(local, count, incoming, incoming_count, merged);
        free(local);
        free(incoming);
        local = merged;
        count += incoming_count;
    }

    double end = MPI_Wtime();
    if (rank == 0)
    {
        for (int i = 1; i < n; i++)
        {
            if (local[i - 1] > local[i])
            {
                fprintf(stderr, "Sorting failed.\n");
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
        }

        if (n <= 20)
        {
            printf("Sorted array:");
            for (int i = 0; i < n; i++)
                printf(" %d", local[i]);
            printf("\n");
        }

        printf("Parallel execution time: %.9f seconds\n", end - start - communication);
        printf("Communication time: %.9f seconds\n", communication);
        printf("Total MPI time: %.9f seconds\n", end - start);
    }

    free(local);
    MPI_Finalize();
    return 0;
}
