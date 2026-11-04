
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

/* sendbuf at root: p*count ints (chunk for rank i at index i*count). */
int CustomScatterV2(const void *sendbuf, int count,
                    MPI_Datatype datatype, void *recvbuf,
                    int root, MPI_Comm comm)
{
    int rank, p;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &p);

    if (p < 2 || (p & (p - 1)) != 0 ||
        root < 0 || root >= p)
        return -1;

    int *work = (int *)malloc(p * count * sizeof(int));
    int v = (rank - root + p) % p;

    if (rank == root)
    {
        const int *src = (const int *)sendbuf;
        for (int i = 0; i < p; i++)
        {
            int vi = (i - root + p) % p;
            for (int j = 0; j < count; j++)
                work[vi * count + j] = src[i * count + j];
        }
    }

    int distance = p / 2;

    while (distance >= 1)
    {
        if (v % (2 * distance) == 0)
        {
            int rv       = v + distance;
            int receiver = (rv + root) % p;
            MPI_Send(&work[rv * count], distance * count,
                     datatype, receiver, 0, comm);
        }
        else if (v % (2 * distance) == distance)
        {
            int sv     = v - distance;
            int sender = (sv + root) % p;
            MPI_Recv(&work[v * count], distance * count,
                     datatype, sender, 0, comm, MPI_STATUS_IGNORE);
        }

        distance /= 2;
    }

    int *dst = (int *)recvbuf;
    for (int j = 0; j < count; j++)
        dst[j] = work[v * count + j];

    free(work);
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

    int result = CustomScatterV2(
        sendbuf, 4, MPI_INT, recvbuf, root, MPI_COMM_WORLD);

    if (result == 0)
        printf("Rank %d received: %d %d %d %d\n",
               rank, recvbuf[0], recvbuf[1], recvbuf[2], recvbuf[3]);
    else if (rank == 0)
        printf("Error: V2 requires a power-of-2 process count and valid root.\n");

    if (rank == root) free(sendbuf);
    MPI_Finalize();
    return 0;
}
