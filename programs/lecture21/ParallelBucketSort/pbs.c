#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

static int bucket_index(int value, int min, int p, long long range)
{
    return (int)(((long long)value - min) * p / range);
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
            printf("Usage: mpirun -np <p> ./pbs <n>\n");
        MPI_Finalize();
        return 1;
    }

    int base = n / p;
    int extra = n % p;
    int count = base + (rank < extra);
    int *array = NULL, *counts = NULL, *displs = NULL;
    int *local = malloc((count > 0 ? count : 1) * sizeof(int));
    int frequency[100] = {0};
    if (local == NULL)
        MPI_Abort(MPI_COMM_WORLD, 1);

    if (rank == 0)
    {
        array = malloc(n * sizeof(int));
        counts = malloc(p * sizeof(int));
        displs = malloc(p * sizeof(int));
        if (array == NULL || counts == NULL || displs == NULL)
            MPI_Abort(MPI_COMM_WORLD, 1);

        int offset = 0;
        for (int r = 0; r < p; r++)
        {
            counts[r] = base + (r < extra);
            displs[r] = offset;
            offset += counts[r];
        }

        srand(12345);
        for (int i = 0; i < n; i++)
        {
            array[i] = rand() % 100;
            frequency[array[i]]++;
        }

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

    int local_min = INT_MAX, local_max = INT_MIN;
    for (int i = 0; i < count; i++)
    {
        if (local[i] < local_min)
            local_min = local[i];
        if (local[i] > local_max)
            local_max = local[i];
    }

    int min, max;
    double time = MPI_Wtime();
    MPI_Allreduce(&local_min, &min, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(&local_max, &max, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    communication += MPI_Wtime() - time;
    long long range = (long long)max - min + 1;

    int *send_counts = calloc(p, sizeof(int));
    int *send_displs = malloc(p * sizeof(int));
    int *recv_counts = malloc(p * sizeof(int));
    int *recv_displs = malloc(p * sizeof(int));
    int *send_buffer = malloc((count > 0 ? count : 1) * sizeof(int));
    if (send_counts == NULL || send_displs == NULL || recv_counts == NULL ||
        recv_displs == NULL || send_buffer == NULL)
        MPI_Abort(MPI_COMM_WORLD, 1);

    for (int i = 0; i < count; i++)
        send_counts[bucket_index(local[i], min, p, range)]++;

    int offset = 0;
    for (int r = 0; r < p; r++)
    {
        send_displs[r] = offset;
        offset += send_counts[r];
        send_counts[r] = 0;
    }
    // Rebuild the counts as the send buffer is filled.
    for (int i = 0; i < count; i++)
    {
        int bucket = bucket_index(local[i], min, p, range);
        send_buffer[send_displs[bucket] + send_counts[bucket]++] = local[i];
    }

    time = MPI_Wtime();
    MPI_Alltoall(send_counts, 1, MPI_INT, recv_counts, 1, MPI_INT, MPI_COMM_WORLD);
    communication += MPI_Wtime() - time;

    int bucket_size = 0;
    for (int r = 0; r < p; r++)
    {
        recv_displs[r] = bucket_size;
        bucket_size += recv_counts[r];
    }

    int *bucket = malloc((bucket_size > 0 ? bucket_size : 1) * sizeof(int));
    if (bucket == NULL)
        MPI_Abort(MPI_COMM_WORLD, 1);

    time = MPI_Wtime();
    MPI_Alltoallv(send_buffer, send_counts, send_displs, MPI_INT,
                  bucket, recv_counts, recv_displs, MPI_INT, MPI_COMM_WORLD);
    communication += MPI_Wtime() - time;

    for (int i = 1; i < bucket_size; i++)
    {
        int key = bucket[i];
        int j = i;
        while (j > 0 && bucket[j - 1] > key)
        {
            bucket[j] = bucket[j - 1];
            j--;
        }
        bucket[j] = key;
    }

    time = MPI_Wtime();
    MPI_Gather(&bucket_size, 1, MPI_INT, counts, 1, MPI_INT, 0, MPI_COMM_WORLD);
    communication += MPI_Wtime() - time;

    if (rank == 0)
    {
        offset = 0;
        for (int r = 0; r < p; r++)
        {
            displs[r] = offset;
            offset += counts[r];
        }
        if (offset != n)
        {
            fprintf(stderr, "Sorting failed.\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    time = MPI_Wtime();
    MPI_Gatherv(bucket, bucket_size, MPI_INT, array, counts, displs, MPI_INT,
                0, MPI_COMM_WORLD);
    double end = MPI_Wtime();
    communication += end - time;

    double total = end - start;
    double times[3] = {total - communication, communication, total};
    double max_times[3];
    MPI_Reduce(times, max_times, 3, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0)
    {
        for (int i = 0; i < n; i++)
        {
            int value = array[i];
            if (value < 0 || value >= 100 || --frequency[value] < 0 ||
                (i > 0 && array[i - 1] > value))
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

        printf("Parallel execution time: %.9f seconds\n", max_times[0]);
        printf("Communication time: %.9f seconds\n", max_times[1]);
        printf("Total MPI time: %.9f seconds\n", max_times[2]);
    }

    free(array);
    free(counts);
    free(displs);
    free(local);
    free(send_counts);
    free(send_displs);
    free(recv_counts);
    free(recv_displs);
    free(send_buffer);
    free(bucket);
    MPI_Finalize();
    return 0;
}
