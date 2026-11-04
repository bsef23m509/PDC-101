#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

int main(int argc, char **argv)
{
    int rank, p;
    unsigned int seed = argc > 2 ? atoi(argv[2]) : time(NULL);

    if (argc < 2)
    {
        if (rank == 0)
            printf("Usage: mpirun -np P ./p N [seed]\n");
        MPI_Finalize();
        return 1;
    }

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);

    long long n = atoll(argv[1]);
    long long piece = n / p + (rank < n % p);
    long long start = rank * (n / p) +
                      (rank < n % p ? rank : n % p);
    long long local_count = 0;
    long long global_count = 0;
    double local_time, global_time;

    double *pointsX = NULL;
    double *pointsY = NULL;

    double *localX = malloc((piece ? piece : 1) * sizeof(double));
    double *localY = malloc((piece ? piece : 1) * sizeof(double));

    if (rank == 0)
    {
        srand(seed);
        pointsX = malloc(n * sizeof(double));
        pointsY = malloc(n * sizeof(double));

        for (long long i = 0; i < n; i++)
        {
            pointsX[i] = rand() / (double)RAND_MAX;
            pointsY[i] = rand() / (double)RAND_MAX;
        }
    }

    if (rank == 0)
    {
        for (long long int i = 0; i < piece; i++)
        {
            localX[i] = pointsX[start + i];
            localY[i] = pointsY[start + i];
        }

        for (long long dest = 1; dest < p; dest++)
        {
            long long s = dest * (n / p) +
                          (dest < n % p ? dest : n % p);
            long long l = n / p + (dest < n % p);

            MPI_Send(pointsX + s, (long long)l, MPI_INT, dest, 1,
                     MPI_COMM_WORLD);
            MPI_Send(pointsY + s, (long long)l, MPI_INT, dest, 2,
                     MPI_COMM_WORLD);
        }
    }
    else
    {
        MPI_Recv(localX, (long long)piece, MPI_INT, 0, 1, MPI_COMM_WORLD,
                 MPI_STATUS_IGNORE);
        MPI_Recv(localY, (long long)piece, MPI_INT, 0, 2, MPI_COMM_WORLD,
                 MPI_STATUS_IGNORE);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double s_time = MPI_Wtime();

    for (long long i = 0; i < piece; i++)
    {
        double ans = (localX[i] * localX[i]) + (localY[i] * localY[i]);
        if (ans <= 1.0)
        {
            local_count++;
        }
    }

    MPI_Reduce(&local_count, &global_count, 1, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

    // printf("%.lli %lli \n", local_count, global_count);

    local_time = MPI_Wtime() - s_time;

    MPI_Reduce(&local_time, &global_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0)
    {
        double pi = (4 * global_count) / (long double)n;
        printf("Pi: %.6f \n", pi);
        printf("max time: %.6f \n", global_time);
    }

    MPI_Finalize();
    return 0;
}
