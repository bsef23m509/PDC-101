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

static void parallel_quick_sort(int *array, int count, MPI_Comm group,
                                double *communication)
{
    int rank, p;
    MPI_Comm_rank(group, &rank);
    MPI_Comm_size(group, &p);

    if (p == 1)
    {
        quick_sort(array, count);
        return;
    }

    double time = MPI_Wtime();
    MPI_Bcast(&count, 1, MPI_INT, 0, group);
    *communication += MPI_Wtime() - time;
    if (count < 2)
        return;

    int left_count = 0;
    if (rank == 0)
        left_count = partition(array, count);

    int half = p / 2;
    MPI_Comm child;
    time = MPI_Wtime();
    MPI_Comm_split(group, rank >= half, rank, &child);
    *communication += MPI_Wtime() - time;

    int child_count = 0;
    int right_count = 0;
    int *child_array = NULL;
    if (rank == 0)
    {
        child_array = array;
        child_count = left_count;
        right_count = count - left_count - 1;

        time = MPI_Wtime();
        MPI_Send(&right_count, 1, MPI_INT, half, 0, group);
        if (right_count > 0)
            MPI_Send(array + left_count + 1, right_count, MPI_INT, half, 1, group);
        *communication += MPI_Wtime() - time;
    }
    else if (rank == half)
    {
        time = MPI_Wtime();
        MPI_Recv(&child_count, 1, MPI_INT, 0, 0, group, MPI_STATUS_IGNORE);
        *communication += MPI_Wtime() - time;

        child_array = allocate(child_count);
        if (child_count > 0)
        {
            time = MPI_Wtime();
            MPI_Recv(child_array, child_count, MPI_INT, 0, 1, group, MPI_STATUS_IGNORE);
            *communication += MPI_Wtime() - time;
        }
    }

    parallel_quick_sort(child_array, child_count, child, communication);

    time = MPI_Wtime();
    MPI_Comm_free(&child);
    if (rank == 0 && right_count > 0)
        MPI_Recv(array + left_count + 1, right_count, MPI_INT, half, 2, group, MPI_STATUS_IGNORE);
    else if (rank == half && child_count > 0)
        MPI_Send(child_array, child_count, MPI_INT, 0, 2, group);
    *communication += MPI_Wtime() - time;

    if (rank == half)
        free(child_array);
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
            printf("Usage: mpirun -np <p> ./pqs <n>\n");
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
    parallel_quick_sort(array, rank == 0 ? n : 0, MPI_COMM_WORLD, &communication);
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
