
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

/* In step k, rank < 2^k sends to rank | (1<<k);
   rank in [2^k, 2^(k+1)) receives from rank ^ (1<<k). */
int CustomHypercubeBroadcastV1(void *buffer, int count,
                                MPI_Datatype datatype, int root,
                                MPI_Comm comm)
{
    int rank, p;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &p);

    if (root != 0 || p < 2 || (p & (p - 1)) != 0)
        return -1;

    int d = 0;
    while ((1 << d) < p) d++;

    for (int k = 0; k < d; k++)
    {
        int bit = 1 << k;

        if (rank < bit)
        {
            MPI_Send(buffer, count, datatype, rank | bit, 0, comm);
        }
        else if (rank >= bit && rank < 2 * bit)
        {
            MPI_Recv(buffer, count, datatype, rank ^ bit, 0, comm,
                     MPI_STATUS_IGNORE);
        }
    }

    return 0;
}

int main(int argc, char *argv[])
{
    MPI_Init(&argc, &argv);

    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    int root = 0;
    int data[4];

    if (rank == root)
    { data[0] = 100; data[1] = 200; data[2] = 300; data[3] = 400; }
    else
    { data[0] = 0; data[1] = 0; data[2] = 0; data[3] = 0; }

    int result = CustomHypercubeBroadcastV1(
        data, 4, MPI_INT, root, MPI_COMM_WORLD);

    if (result == 0)
        printf("Rank %d received: %d %d %d %d\n",
               rank, data[0], data[1], data[2], data[3]);
    else if (rank == 0)
        printf("Error: V1 requires a power-of-2 process count and root 0.\n");

    MPI_Finalize();
    return 0;
}
