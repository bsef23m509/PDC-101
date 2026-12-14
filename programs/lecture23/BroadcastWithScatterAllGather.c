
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

    if (n <= 0 || n % p != 0)
    {
        if (rank == 0)
            printf("Provide positive n divisible by p\n");

        MPI_Finalize();
        return 1;
    }

    int count = n / p;

    int *array1 = malloc(n * sizeof(int));
    int *array2 = malloc(n * sizeof(int));
    int *local = malloc(count * sizeof(int));

    if (rank == 0)
    {
        for (int i = 0; i < n; i++)
        {
            array1[i] = rand() % 100;
            array2[i] = array1[i];
        }
    }

    double start, elapsed;
    double bcastTime, scatterAllgatherTime;

    // Approach 1: MPI_Bcast

    MPI_Barrier(MPI_COMM_WORLD);
    start = MPI_Wtime();

    MPI_Bcast(array1, n, MPI_INT, 0, MPI_COMM_WORLD);

    elapsed = MPI_Wtime() - start;

    MPI_Reduce(&elapsed, &bcastTime, 1, MPI_DOUBLE,
               MPI_MAX, 0, MPI_COMM_WORLD);

    // Approach 2: Scatter + Allgather

    MPI_Barrier(MPI_COMM_WORLD);
    start = MPI_Wtime();

    MPI_Scatter(array2, count, MPI_INT,
                local, count, MPI_INT,
                0, MPI_COMM_WORLD);

    MPI_Allgather(local, count, MPI_INT,
                  array2, count, MPI_INT,
                  MPI_COMM_WORLD);

    elapsed = MPI_Wtime() - start;

    MPI_Reduce(&elapsed, &scatterAllgatherTime,
               1, MPI_DOUBLE, MPI_MAX,
               0, MPI_COMM_WORLD);

    // Verify correctness
    int correct = 1;

    for (int i = 0; i < n; i++)
    {
        if (array1[i] != array2[i])
        {
            correct = 0;
            break;
        }
    }

    int allCorrect;

    MPI_Reduce(&correct, &allCorrect, 1, MPI_INT,
               MPI_MIN, 0, MPI_COMM_WORLD);

    
    // Performance comparison
    if (rank == 0)
    {

        printf("MPI_Bcast Time:      %.9f seconds\n",
               bcastTime);

        printf("Scatter + Allgather: %.9f seconds\n",
               scatterAllgatherTime);

        if (bcastTime > 0 && scatterAllgatherTime > 0)
        {
            double ratio = bcastTime / scatterAllgatherTime;

            printf("Speedup Ratio:       %.4f\n", ratio);

            if (ratio > 1)
                printf("Scatter + Allgather is %.4fx faster\n",
                       ratio);
            else if (ratio < 1)
                printf("MPI_Bcast is %.4fx faster\n",
                       1.0 / ratio);
            else
                printf("Both approaches are equally fast\n");
        }
    }

    free(array1);
    free(array2);
    free(local);

    MPI_Finalize();
    return 0;
}
