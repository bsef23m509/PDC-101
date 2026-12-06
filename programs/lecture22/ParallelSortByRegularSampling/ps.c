#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

static int *allocate_array(size_t count)
{
    int *array = malloc((count > 0 ? count : 1) * sizeof(int));
    if (array == NULL)
        MPI_Abort(MPI_COMM_WORLD, 1);
    return array;
}

static int compare_ints(const void *a, const void *b)
{
    int x = *(const int *)a;
    int y = *(const int *)b;
    return (x > y) - (x < y);
}

static int upper_bound(const int *array, int first, int last, int splitter)
{
    while (first < last)
    {
        int mid = first + (last - first) / 2;
        if (array[mid] <= splitter)
            first = mid + 1;
        else
            last = mid;
    }
    return first;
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
            printf("Usage: mpirun -np <p> ./ps <n>\n");
        MPI_Finalize();
        return 1;
    }

    int base = n / p;
    int extra = n % p;
    int local_count = base + (rank < extra);
    int *array = NULL, *counts = NULL, *displs = NULL;
    int *local = allocate_array(local_count);

    if (rank == 0)
    {
        array = allocate_array(n);
        counts = allocate_array(p);
        displs = allocate_array(p);

        int offset = 0;
        for (int r = 0; r < p; r++)
        {
            counts[r] = base + (r < extra);
            displs[r] = offset;
            offset += counts[r];
        }

        srand(12345);
        for (int i = 0; i < n; i++)
            array[i] = rand() % 100;

        if (n <= 50)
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
                 local, local_count, MPI_INT, 0, MPI_COMM_WORLD);
    qsort(local, local_count, sizeof(int), compare_ints);

    int *samples = allocate_array(p - 1);
    int *splitters = allocate_array(p - 1);
    size_t sample_count = (size_t)p * (p - 1);
    int *all_samples = rank == 0 ? allocate_array(sample_count) : NULL;

    // Empty ranks contribute placeholder samples to keep the gather counts equal.
    for (int i = 1; i < p; i++)
        samples[i - 1] = local_count > 0
                            ? local[(long long)i * local_count / p]
                            : INT_MAX;

    MPI_Gather(samples, p - 1, MPI_INT, all_samples, p - 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (rank == 0)
    {
        qsort(all_samples, sample_count, sizeof(int), compare_ints);
        for (int i = 0; i < p - 1; i++)
            splitters[i] = all_samples[(size_t)i * p + p / 2];
    }
    MPI_Bcast(splitters, p - 1, MPI_INT, 0, MPI_COMM_WORLD);
    free(samples);
    free(all_samples);

    int *send_counts = allocate_array(p);
    int *send_displs = allocate_array(p);
    int *recv_counts = allocate_array(p);
    int *recv_displs = allocate_array(p);

    int first = 0;
    for (int r = 0; r < p - 1; r++)
    {
        int last = upper_bound(local, first, local_count, splitters[r]);
        send_displs[r] = first;
        send_counts[r] = last - first;
        first = last;
    }
    send_displs[p - 1] = first;
    send_counts[p - 1] = local_count - first;
    free(splitters);

    MPI_Alltoall(send_counts, 1, MPI_INT, recv_counts, 1, MPI_INT, MPI_COMM_WORLD);

    int recv_count = 0;
    for (int r = 0; r < p; r++)
    {
        recv_displs[r] = recv_count;
        recv_count += recv_counts[r];
    }

    int *received = allocate_array(recv_count);
    int *merged = allocate_array(recv_count);
    MPI_Alltoallv(local, send_counts, send_displs, MPI_INT,
                  received, recv_counts, recv_displs, MPI_INT, MPI_COMM_WORLD);

    // Merge by taking the smallest remaining head from the sorted runs.
    for (int i = 0; i < recv_count; i++)
    {
        int smallest = -1;
        for (int r = 0; r < p; r++)
        {
            if (recv_counts[r] > 0 &&
                (smallest == -1 || received[recv_displs[r]] < received[recv_displs[smallest]]))
                smallest = r;
        }
        merged[i] = received[recv_displs[smallest]++];
        recv_counts[smallest]--;
    }

    MPI_Gather(&recv_count, 1, MPI_INT, counts, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (rank == 0)
    {
        int offset = 0;
        for (int r = 0; r < p; r++)
        {
            displs[r] = offset;
            offset += counts[r];
        }
    }

    MPI_Gatherv(merged, recv_count, MPI_INT, array, counts, displs, MPI_INT,
                0, MPI_COMM_WORLD);
    double elapsed = MPI_Wtime() - start;

    if (rank == 0)
    {
        if (n <= 50)
        {
            printf("Sorted array:");
            for (int i = 0; i < n; i++)
                printf(" %d", array[i]);
            printf("\n");
        }

        printf("Parallel execution time: %.9f seconds\n", elapsed);
    }

    free(array);
    free(counts);
    free(displs);
    free(local);
    free(send_counts);
    free(send_displs);
    free(recv_counts);
    free(recv_displs);
    free(received);
    free(merged);
    MPI_Finalize();
    return 0;
}
