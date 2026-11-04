
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

int CustomBroadcastV1(void *buffer, int count,
                      MPI_Datatype datatype, int root,
                      MPI_Comm comm)
{
    int rank, p;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &p);

    if (root != 0 || p < 2 || (p & (p - 1)) != 0)
        return -1;

    int distance = p / 2;

    while (distance >= 1)
    {
        if (rank % (2 * distance) == 0)
        {
            MPI_Send(buffer, count, datatype,
                     rank + distance, 0, comm);
        }
        else if (rank % (2 * distance) == distance)
        {
            MPI_Recv(buffer, count, datatype,
                     rank - distance, 0, comm,
                     MPI_STATUS_IGNORE);
        }

        distance /= 2;
    }

    return 0;
}

int main(int argc, char *argv[])
{
    MPI_Init(&argc, &argv);

    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    int root = (argc > 1) ? atoi(argv[1]) : 0;
    int data[4] = {10, 20, 30, 40};

    if (root == 0)
    {
        data[0] = 100;
        data[1] = 200;
        data[2] = 300;
        data[3] = 400;
    }

    int result = CustomBroadcastV1(
        data, 4, MPI_INT, root, MPI_COMM_WORLD);

    if (result == 0)
    {
        printf("Rank %d received: %d %d %d %d\n",
               rank, data[0], data[1], data[2], data[3]);
    }
    else if (rank == 0)
    {
        printf("Error: V1 requires a power-of-2 process count and root 0.\n");
    }

    MPI_Finalize();
    return 0;
}
