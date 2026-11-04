
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

int CustomBroadcastV3(void *buffer, int count,
                      MPI_Datatype datatype, int root,
                      MPI_Comm comm)
{
    int rank, p;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &p);

    if (p < 2 || root < 0 || root >= p)
        return -1;

    int v = (rank - root + p) % p;

    // Find the largest power of 2 strictly less than p.
    int distance = 1;

    while (distance <= (p - 1) / 2)
        distance *= 2;

    while (distance >= 1)
    {
        int block = 2 * distance;
        int remainder = v % block;

        if (remainder == 0)
        {
            int receiver_v = v + distance;

            // Send only if the receiver exists.
            if (receiver_v < p)
            {
                int receiver = (receiver_v + root) % p;

                MPI_Send(buffer, count, datatype,
                         receiver, 0, comm);
            }
        }
        else if (remainder == distance)
        {
            int sender_v = v - distance;
            int sender = (sender_v + root) % p;

            MPI_Recv(buffer, count, datatype,
                     sender, 0, comm,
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

    if (argc != 2)
    {
        if (rank == 0)
            printf("Usage: mpirun -np P ./v3 <root>\n");

        MPI_Finalize();
        return 1;
    }

    int root = atoi(argv[1]);
    int data[4] = {10, 20, 30, 40};

    if (rank == root)
    {
        data[0] = 100;
        data[1] = 200;
        data[2] = 300;
        data[3] = 400;
    }

    int result = CustomBroadcastV3(
        data, 4, MPI_INT, root, MPI_COMM_WORLD);

    if (result == 0)
    {
        printf("Rank %d received: %d %d %d %d\n",
               rank, data[0], data[1], data[2], data[3]);
    }
    else if (rank == 0)
    {
        printf("Error: V3 requires p >= 2 and a valid root.\n");
    }

    MPI_Finalize();
    return 0;
}
