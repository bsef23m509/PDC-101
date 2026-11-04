
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

/* Hardcodes addition (MPI_SUM) over int arrays. */
int CustomReduceV1(const void *sendbuf, void *recvbuf, int count,
                   MPI_Datatype datatype, MPI_Op op, int root,
                   MPI_Comm comm)
{
    int rank, p;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &p);

    if (root != 0 || p < 2 || (p & (p - 1)) != 0)
        return -1;


    int *work = (int *)malloc(count * sizeof(int));
    int *temp = (int *)malloc(count * sizeof(int));
    const int *src = (const int *)sendbuf;

    for (int i = 0; i < count; i++)
        work[i] = src[i];

    int distance = 1;

    while (distance < p)
    {
        if (rank % (2 * distance) == distance)
        {
            MPI_Send(work, count, datatype,
                     rank - distance, 0, comm);
            break;
        }
        else if (rank % (2 * distance) == 0)
        {
            MPI_Recv(temp, count, datatype,
                     rank + distance, 0, comm,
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

    int root = 0;

    int sendbuf[4] = { rank+1, (rank+1)*2, (rank+1)*3, (rank+1)*4 };
    int recvbuf[4] = { 0, 0, 0, 0 };

    int result = CustomReduceV1(
        sendbuf, recvbuf, 4, MPI_INT, MPI_SUM, root, MPI_COMM_WORLD);

    if (result == 0)
    {
        if (rank == root)
            printf("Root %d reduced: %d %d %d %d\n",
                   root, recvbuf[0], recvbuf[1], recvbuf[2], recvbuf[3]);
    }
    else if (rank == 0)
        printf("Error: V1 requires a power-of-2 process count and root 0.\n");

    MPI_Finalize();
    return 0;
}
