
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

/* Hardcodes addition (MPI_SUM) over int arrays. */
int CustomReduceV2(const void *sendbuf, void *recvbuf, int count,
                   MPI_Datatype datatype, MPI_Op op, int root,
                   MPI_Comm comm)
{
    int rank, p;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &p);

    if (p < 2 || (p & (p - 1)) != 0 ||
        root < 0 || root >= p)
        return -1;

    int *work = (int *)malloc(count * sizeof(int));
    int *temp = (int *)malloc(count * sizeof(int));
    const int *src = (const int *)sendbuf;

    for (int i = 0; i < count; i++)
        work[i] = src[i];

    /* Virtual rank v maps this process into a root-0 view. */
    int v = (rank - root + p) % p;
    int distance = 1;

    while (distance < p)
    {
        if (v % (2 * distance) == distance)
        {
            int receiver_v = v - distance;
            int receiver   = (receiver_v + root) % p;

            MPI_Send(work, count, datatype, receiver, 0, comm);
            break;
        }
        else if (v % (2 * distance) == 0)
        {
            int sender_v = v + distance;
            int sender   = (sender_v + root) % p;

            MPI_Recv(temp, count, datatype, sender, 0, comm,
                     MPI_STATUS_IGNORE);

            for (int i = 0; i < count; i++)
                work[i] += temp[i];
        }

        distance *= 2;
    }

    if (rank == root)
    {
        int *dst = (int *)recvbuf;
        for (int i = 0; i < count; i++)
            dst[i] = work[i];
    }

    free(work);
    free(temp);
    return 0;
}

int main(int argc, char *argv[])
{
    MPI_Init(&argc, &argv);

    int rank, p;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);

    if (argc != 2)
    {
        if (rank == 0)
            printf("Usage: mpirun -np P ./v2 <root>\n");

        MPI_Finalize();
        return 1;
    }

    int root = atoi(argv[1]);

    int sendbuf[4] = { rank+1, (rank+1)*2, (rank+1)*3, (rank+1)*4 };
    int recvbuf[4] = { 0, 0, 0, 0 };

    int result = CustomReduceV2(
        sendbuf, recvbuf, 4, MPI_INT, MPI_SUM, root, MPI_COMM_WORLD);

    if (result == 0)
    {
        if (rank == root)
            printf("Root %d reduced: %d %d %d %d\n",
                   root, recvbuf[0], recvbuf[1], recvbuf[2], recvbuf[3]);
    }
    else if (rank == 0)
        printf("Error: V2 requires a power-of-2 process count and valid root.\n");

    MPI_Finalize();
    return 0;
}
