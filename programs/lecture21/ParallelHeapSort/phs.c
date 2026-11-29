#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

static void heapify(int *array, int count, int root)
{
    while (root < count / 2)
    {
        int child = 2 * root + 1;
        if (child + 1 < count && array[child + 1] > array[child])
            child++;
        if (array[root] >= array[child])
            break;

        int temp = array[root];
        array[root] = array[child];
        array[child] = temp;
        root = child;
    }
}

static void heap_sort(int *array, int count)
{
    for (int i = count / 2 - 1; i >= 0; i--)
        heapify(array, count, i);

    for (int i = count - 1; i > 0; i--)
    {
        int temp = array[0];
        array[0] = array[i];
        array[i] = temp;
        heapify(array, i, 0);
    }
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
            printf("Usage: mpirun -np <p> ./phs <n>\n");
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
    free(array);
    free(counts);
    free(displs);

    heap_sort(local, count);

    int active = n < p ? n : p;
    for (unsigned int step = 1; rank < active && step < (unsigned int)active; step *= 2)
    {
        int partner = rank ^ (int)step;
        if (partner < rank)
        {
            double time = MPI_Wtime();
            MPI_Send(&count, 1, MPI_INT, partner, 0, MPI_COMM_WORLD);
            MPI_Send(local, count, MPI_INT, partner, 1, MPI_COMM_WORLD);
            communication += MPI_Wtime() - time;
            break;
        }
        if (partner >= active)
            continue;

        int incoming_count;
        double time = MPI_Wtime();
        MPI_Recv(&incoming_count, 1, MPI_INT, partner, 0,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        communication += MPI_Wtime() - time;

        int *incoming = malloc(incoming_count * sizeof(int));
        int *merged = malloc((count + incoming_count) * sizeof(int));
        if (incoming == NULL || merged == NULL)
            MPI_Abort(MPI_COMM_WORLD, 1);

        time = MPI_Wtime();
        MPI_Recv(incoming, incoming_count, MPI_INT, partner, 1,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        communication += MPI_Wtime() - time;

        merge(local, count, incoming, incoming_count, merged);
        free(local);
        free(incoming);
        local = merged;
        count += incoming_count;
    }

    double total = MPI_Wtime() - start;
    double times[3] = {total - communication, communication, total};
    double max_times[3];
    MPI_Reduce(times, max_times, 3, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0)
    {
        if (count != n)
        {
            fprintf(stderr, "Sorting failed.\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        for (int i = 0; i < n; i++)
        {
            int value = local[i];
            if (value < 0 || value >= 100 || --frequency[value] < 0 ||
                (i > 0 && local[i - 1] > value))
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

        printf("Parallel execution time: %.9f seconds\n", max_times[0]);
        printf("Communication time: %.9f seconds\n", max_times[1]);
        printf("Total MPI time: %.9f seconds\n", max_times[2]);
    }

    free(local);
    MPI_Finalize();
    return 0;
}
