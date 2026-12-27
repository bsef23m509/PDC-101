#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

int compare(const void* a, const void*b) {
    return *((int *) a) - *((int *) b); 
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
            printf("Usage: mpirun -np <p> ./pis <n>\n");
        MPI_Finalize();
        return 1;
    }

    int base = n / p;
    int extra = n % p;
    int count = base + (rank < extra);

    int *array = NULL, *counts = NULL, *displs = NULL;
    int *local = malloc((base + (extra > 0)) * sizeof(int));

    int *local_freq = calloc(100, sizeof(int));
    int *global_freq = NULL;

    if (local == NULL)
        MPI_Abort(MPI_COMM_WORLD, 1);

    if (rank == 0)
    {
        global_freq = calloc(100, sizeof(int));

        array = malloc(n * sizeof(int));
        counts = malloc(p * sizeof(int));
        displs = malloc(p * sizeof(int));

        if (array == NULL || counts == NULL || displs == NULL)
            MPI_Abort(MPI_COMM_WORLD, 1);

        // distribution calculations
        int start = 0;
        for (int r = 0; r < p; r++)
        {
            counts[r] = base + (r < extra);
            displs[r] = start;
            start += counts[r];
        }

        // generating array (range 1-100)
        srand(12345);
        for (int i = 0; i < n; i++)
            array[i] = rand() % 100 + 1;

        // for debugging
        if (n <= 20)
        {
            printf("Initial array:");
            for (int i = 0; i < n; i++)
                printf(" %d", array[i]);
            printf("\n");
        }

        // sorting
        qsort(array, n, sizeof(int), compare);

        // for debugging
        if (n <= 20)
        {
            printf("Sorted array:");
            for (int i = 0; i < n; i++)
                printf(" %d", array[i]);
            printf("\n");
        }
    }
    
    // distribution
    MPI_Scatterv(array, counts, displs, MPI_INT,
                 local, count, MPI_INT, 0, MPI_COMM_WORLD);

    // calculating freq locally of each digit
    for (int i = 0; i < count; i++)
        local_freq[local[i]]++;
    

    // combining local frequencies globally in rank 0 (root)
    MPI_Reduce(local_freq, global_freq, 100, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);

    // calculating more than occuring values 
    if (rank == 0) {
        int occuring = 0;

        for (int i = 0; i < 100; i++) {
            if (global_freq[i] > 1)
                occuring++;
        }

        printf("Number of distinct values occuring more than once: %d \n", occuring);
    }

    // freeing memory
    free(array);
    free(counts);
    free(displs);
    free(local);
    free(local_freq);
    free(global_freq);
    MPI_Finalize();
    return 0;
}
