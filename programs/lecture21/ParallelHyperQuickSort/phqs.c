#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

static int *allocate(int count)
{
    int *array = malloc((count > 0 ? count : 1) * sizeof(int));
    if (array == NULL)
        MPI_Abort(MPI_COMM_WORLD, 1);
    return array;
}

static int partition_values(int *array, int count, int pivot)
{
    int left = 0;
    for (int i = 0; i < count; i++)
    {
        if (array[i] < pivot)
        {
            int temp = array[left];
            array[left] = array[i];
            array[i] = temp;
            left++;
        }
    }
    return left;
}

static int partition(int *array, int count)
{
    int mid = count / 2;
    int pivot = array[mid];
    array[mid] = array[count - 1];
    int left = partition_values(array, count - 1, pivot);
    array[count - 1] = array[left];
    array[left] = pivot;
    return left;
}

static void quick_sort(int *array, int count)
{
    while (count > 1)
    {
        int left = partition(array, count);
        int right = count - left - 1;

        // Recurse on the smaller partition to limit stack use.
        if (left < right)
        {
            quick_sort(array, left);
            array += left + 1;
            count = right;
        }
        else
        {
            quick_sort(array + left + 1, right);
            count = left;
        }
    }
}

static int lower_bound(const int *array, int count, int pivot)
{
    int low = 0, high = count;
    while (low < high)
    {
        int mid = low + (high - low) / 2;
        if (array[mid] < pivot)
            low = mid + 1;
        else
            high = mid;
    }
    return low;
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

static void hyper_quick_sort(int *array, int n, int rank, int p, double *communication)
{
    int *counts = NULL, *displs = NULL;
    if (rank == 0)
    {
        counts = allocate(p);
        displs = allocate(p);
        int offset = 0;
        for (int r = 0; r < p; r++)
        {
            counts[r] = n / p + (r < n % p);
            displs[r] = offset;
            offset += counts[r];
        }
    }

    int count = n / p + (rank < n % p);
    int *local = allocate(count);
    double time = MPI_Wtime();
    MPI_Scatterv(array, counts, displs, MPI_INT,
                 local, count, MPI_INT, 0, MPI_COMM_WORLD);
    *communication += MPI_Wtime() - time;
    quick_sort(local, count);

    int dimensions = 0;
    for (int size = p; size > 1; size /= 2)
        dimensions++;

    MPI_Comm group = MPI_COMM_WORLD;
    for (int k = dimensions - 1; k >= 0; k--)
    {
        int group_rank;
        MPI_Comm_rank(group, &group_rank);

        int candidate = count > 0 ? group_rank : INT_MAX;
        int pivot_rank;
        time = MPI_Wtime();
        MPI_Allreduce(&candidate, &pivot_rank, 1, MPI_INT, MPI_MIN, group);
        *communication += MPI_Wtime() - time;
        if (pivot_rank == INT_MAX)
            break;

        int pivot = group_rank == pivot_rank ? local[count / 2] : 0;
        time = MPI_Wtime();
        MPI_Bcast(&pivot, 1, MPI_INT, pivot_rank, group);
        *communication += MPI_Wtime() - time;

        int lower = lower_bound(local, count, pivot);
        int partner = rank ^ (1 << k);
        int bit = (rank >> k) & 1;
        int keep_count = bit ? count - lower : lower;
        int send_count = count - keep_count;
        int *keep = local + (bit ? lower : 0);
        int *send = local + (bit ? 0 : lower);
        int recv_count;

        time = MPI_Wtime();
        MPI_Sendrecv(&send_count, 1, MPI_INT, partner, 0,
                     &recv_count, 1, MPI_INT, partner, 0,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        *communication += MPI_Wtime() - time;

        int *incoming = allocate(recv_count);
        int *merged = allocate(keep_count + recv_count);
        time = MPI_Wtime();
        MPI_Sendrecv(send, send_count, MPI_INT, partner, 1,
                     incoming, recv_count, MPI_INT, partner, 1,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        *communication += MPI_Wtime() - time;

        merge(keep, keep_count, incoming, recv_count, merged);
        free(incoming);
        free(local);
        local = merged;
        count = keep_count + recv_count;

        MPI_Comm next_group;
        time = MPI_Wtime();
        MPI_Comm_split(group, bit, rank, &next_group);
        if (group != MPI_COMM_WORLD)
            MPI_Comm_free(&group);
        group = next_group;
        *communication += MPI_Wtime() - time;
    }

    time = MPI_Wtime();
    if (group != MPI_COMM_WORLD)
        MPI_Comm_free(&group);
    MPI_Gather(&count, 1, MPI_INT, counts, 1, MPI_INT, 0, MPI_COMM_WORLD);
    *communication += MPI_Wtime() - time;

    if (rank == 0)
    {
        int offset = 0;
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
    MPI_Gatherv(local, count, MPI_INT, array, counts, displs, MPI_INT,
                0, MPI_COMM_WORLD);
    *communication += MPI_Wtime() - time;

    free(local);
    free(counts);
    free(displs);
}

int main(int argc, char *argv[])
{
    MPI_Init(&argc, &argv);

    int rank, p;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);

    if (p <= 0 || (p & (p - 1)) != 0)
    {
        if (rank == 0)
            fprintf(stderr, "The number of processes must be a power of two.\n");
        MPI_Finalize();
        return 1;
    }

    int n = argc == 2 ? atoi(argv[1]) : 0;
    if (n <= 0)
    {
        if (rank == 0)
            printf("Usage: mpirun -np <p> ./phqs <n>\n");
        MPI_Finalize();
        return 1;
    }

    int *array = NULL;
    int frequency[100] = {0};
    if (rank == 0)
    {
        array = allocate(n);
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

    double communication = 0;
    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();
    hyper_quick_sort(array, n, rank, p, &communication);
    double total = MPI_Wtime() - start;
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
    MPI_Finalize();
    return 0;
}
