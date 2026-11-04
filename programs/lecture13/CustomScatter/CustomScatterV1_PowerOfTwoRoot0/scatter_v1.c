
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>

/* sendbuf at root: p*count ints. Each process gets count ints into recvbuf. */
int CustomScatterV1(const void *sendbuf, int count,
                    MPI_Datatype datatype, void *recvbuf,
                    int root, MPI_Comm comm)
{
    int rank, p;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &p);

    if (root != 0 || p < 2 || (p & (p - 1)) != 0)
        return -1;

    int *work = (int *)malloc(p * count * sizeof(int));

    if (rank == root)
        memcpy(work, sendbuf, p * count * sizeof(int));

    /* Each sender passes the second half of its owned range. */
    int distance = p / 2;

    while (distance >= 1)
    {
        if (rank % (2 * distance) == 0)
        {
            int rv = rank + distance;
            MPI_Send(&work[rv * count], distance * count,
                     datatype, rv, 0, comm);
        }
        else if (rank % (2 * distance) == distance)
        {
            int sv = rank - distance;
            MPI_Recv(&work[rank * count], distance * count,
                     datatype, sv, 0, comm, MPI_STATUS_IGNORE);
        }

        distance /= 2;
    }

    memcpy(recvbuf, &work[rank * count], count * sizeof(int));
    free(work);
    return 0;
}

int main(int argc, char *argv[])
{
    MPI_Init(&argc, &argv);

    int rank, p;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);

    int root = 0;

    int *sendbuf = NULL;
    if (rank == root)
    {
        sendbuf = (int *)malloc(p * 4 * sizeof(int));
        for (int i = 0; i < p; i++)
        {
            sendbuf[i*4+0] = (i+1)*10;
            sendbuf[i*4+1] = (i+1)*20;
            sendbuf[i*4+2] = (i+1)*30;
            sendbuf[i*4+3] = (i+1)*40;
        }
    }

    int recvbuf[4] = {0, 0, 0, 0};

    int result = CustomScatterV1(
        sendbuf, 4, MPI_INT, recvbuf, root, MPI_COMM_WORLD);

    if (result == 0)
        printf("Rank %d received: %d %d %d %d\n",
               rank, recvbuf[0], recvbuf[1], recvbuf[2], recvbuf[3]);
    else if (rank == 0)
        printf("Error: V1 requires a power-of-2 process count and root 0.\n");

    if (rank == root) free(sendbuf);
    MPI_Finalize();
    return 0;
}
