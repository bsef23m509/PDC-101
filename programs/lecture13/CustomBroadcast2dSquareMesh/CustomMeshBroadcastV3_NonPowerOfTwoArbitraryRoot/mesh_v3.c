
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

int CustomMeshBroadcastV3(void *buffer, int count,
                           MPI_Datatype datatype, int root,
                           MPI_Comm comm)
{
    int rank, p;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &p);

    if (p < 2 || root < 0 || root >= p)
        return -1;

    int v = (rank - root + p) % p;

    int distance = 1;
    while (distance <= (p - 1) / 2)
        distance *= 2;

    while (distance >= 1)
    {
        int remainder = v % (2 * distance);

        if (remainder == 0)
        {
            int receiver_v = v + distance;
            if (receiver_v < p)
            {
                int receiver = (receiver_v + root) % p;
                MPI_Send(buffer, count, datatype, receiver, 0, comm);
            }
        }
        else if (remainder == distance)
        {
            int sender = (v - distance + root) % p;
            MPI_Recv(buffer, count, datatype, sender, 0, comm,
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

    int root = (argc >= 2) ? atoi(argv[1]) : 0;
    int data[4];

    if (rank == root)
    { data[0] = 100; data[1] = 200; data[2] = 300; data[3] = 400; }
    else
    { data[0] = 0; data[1] = 0; data[2] = 0; data[3] = 0; }

    int result = CustomMeshBroadcastV3(
        data, 4, MPI_INT, root, MPI_COMM_WORLD);

    if (result == 0)
        printf("Rank %d received: %d %d %d %d\n",
               rank, data[0], data[1], data[2], data[3]);
    else if (rank == 0)
        printf("Error: V3 requires p >= 2 and a valid root.\n");

    MPI_Finalize();
    return 0;
}
