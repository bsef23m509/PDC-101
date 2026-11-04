
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

/* Hardcodes addition (MPI_SUM) over int arrays. */
int CustomReduceV3(const void *sendbuf, void *recvbuf, int count,
                   MPI_Datatype datatype, MPI_Op op, int root,
                   MPI_Comm comm)
{
    int rank, p;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &p);

    if (p < 2 || root < 0 || root >= p)
        return -1;

    int *work = (int *)malloc(count * sizeof(int));
    int *temp = (int *)malloc(count * sizeof(int));
    const int *src = (const int *)sendbuf;

    for (int i = 0; i < count; i++)
        work[i] = src[i];

    int v = (rank - root + p) % p;

    /* Find the largest power of 2 that fits */
    int max_distance = 1;
    while (max_distance <= (p - 1) / 2)
        max_distance *= 2;

    int distance = 1;

    while (distance <= max_distance)
    {
        int remainder = v % (2 * distance);

        if (remainder == distance)
        {
            int receiver_v = v - distance;
            int receiver   = (receiver_v + root) % p;

            MPI_Send(work, count, datatype, receiver, 0, comm);
            break;
        }
        else if (remainder == 0)
        {
            int sender_v = v + distance;

            if (sender_v < p)
            {
                int sender = (sender_v + root) % p;

                MPI_Recv(temp, count, datatype, sender, 0, comm,
                         MPI_STATUS_IGNORE);

                for (int i = 0; i < count; i++)
                    work[i] += temp[i];
            }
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

    int root = (argc >= 2) ? atoi(argv[1]) : 0;

    int sendbuf[4] = { rank+1, (rank+1)*2, (rank+1)*3, (rank+1)*4 };
    int recvbuf[4] = { 0, 0, 0, 0 };

    int result = CustomReduceV3(
        sendbuf, recvbuf, 4, MPI_INT, MPI_SUM, root, MPI_COMM_WORLD);

    if (result == 0)
    {
        if (rank == root)
            printf("Root %d reduced: %d %d %d %d\n",
                   root, recvbuf[0], recvbuf[1], recvbuf[2], recvbuf[3]);
    }
    else if (rank == 0)
        printf("Error: V3 requires p >= 2 and a valid root.\n");

    MPI_Finalize();
    return 0;
}
