
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

/* Virtual rank v = (rank - root + p) % p.
   In step k, v < 2^k sends; v in [2^k, 2^(k+1)) receives. */
int CustomHypercubeBroadcastV2(void *buffer, int count,
                                MPI_Datatype datatype, int root,
                                MPI_Comm comm)
{
    int rank, p;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &p);

    if (p < 2 || (p & (p - 1)) != 0 || root < 0 || root >= p)
        return -1;

    int v = (rank - root + p) % p;

    int d = 0;
    while ((1 << d) < p) d++;

    for (int k = 0; k < d; k++)
    {
        int bit = 1 << k;

        if (v < bit)
        {
            int receiver = ((v | bit) + root) % p;
            MPI_Send(buffer, count, datatype, receiver, 0, comm);
        }
        else if (v >= bit && v < 2 * bit)
        {
            int sender = ((v ^ bit) + root) % p;
            MPI_Recv(buffer, count, datatype, sender, 0, comm,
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

    if (argc != 2)
    {
        if (rank == 0)
            printf("Usage: mpirun -np P ./hyper_v2 <root>\n");
        MPI_Finalize();
        return 1;
    }

    int root = atoi(argv[1]);
    int data[4];

    if (rank == root)
    { data[0] = 100; data[1] = 200; data[2] = 300; data[3] = 400; }
    else
    { data[0] = 0; data[1] = 0; data[2] = 0; data[3] = 0; }

    int result = CustomHypercubeBroadcastV2(
        data, 4, MPI_INT, root, MPI_COMM_WORLD);

    if (result == 0)
        printf("Rank %d received: %d %d %d %d\n",
               rank, data[0], data[1], data[2], data[3]);
    else if (rank == 0)
        printf("Error: V2 requires a power-of-2 process count and valid root.\n");

    MPI_Finalize();
    return 0;
}
