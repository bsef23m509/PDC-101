
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

/* sendcounts[i] = number of ints for process i (all processes pass same array).
   sendbuf at root is laid out contiguously: [chunk0, chunk1, ...]. */
int CustomScattervV1(const void *sendbuf, const int sendcounts[],
                     MPI_Datatype datatype, void *recvbuf,
                     int root, MPI_Comm comm)
{
    int rank, p;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &p);

    if (root != 0 || p < 2 || (p & (p - 1)) != 0)
        return -1;

    /* Compute cumulative offsets by rank (v = rank since root = 0). */
    int *offsets = (int *)malloc((p + 1) * sizeof(int));
    offsets[0] = 0;
    for (int i = 0; i < p; i++)
        offsets[i + 1] = offsets[i] + sendcounts[i];
    int total = offsets[p];

    int *work = (int *)malloc(total * sizeof(int));

    if (rank == root)
    {
        const int *src = (const int *)sendbuf;
        for (int j = 0; j < total; j++)
            work[j] = src[j];
    }

    int distance = p / 2;

    while (distance >= 1)
    {
        if (rank % (2 * distance) == 0)
        {
            int rv       = rank + distance;
            int send_sz  = offsets[rv + distance] - offsets[rv];
            MPI_Send(&work[offsets[rv]], send_sz, datatype, rv, 0, comm);
        }
        else if (rank % (2 * distance) == distance)
        {
            int sv       = rank - distance;
            int recv_sz  = offsets[rank + distance] - offsets[rank];
            MPI_Recv(&work[offsets[rank]], recv_sz, datatype, sv, 0, comm,
                     MPI_STATUS_IGNORE);
        }

        distance /= 2;
    }

    int *dst = (int *)recvbuf;
    for (int j = 0; j < sendcounts[rank]; j++)
        dst[j] = work[offsets[rank] + j];

    free(work);
    free(offsets);
    return 0;
}

int main(int argc, char *argv[])
{
    MPI_Init(&argc, &argv);

    int rank, p;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);

    int root = 0;

    /* Process i gets i+1 ints. */
    int *counts = (int *)malloc(p * sizeof(int));
    for (int i = 0; i < p; i++)
        counts[i] = i + 1;

    int *offsets = (int *)malloc((p + 1) * sizeof(int));
    offsets[0] = 0;
    for (int i = 0; i < p; i++)
        offsets[i + 1] = offsets[i] + counts[i];
    int total = offsets[p];

    int *sendbuf = NULL;
    if (rank == root)
    {
        sendbuf = (int *)malloc(total * sizeof(int));
        for (int i = 0; i < p; i++)
            for (int j = 0; j < counts[i]; j++)
                sendbuf[offsets[i] + j] = (i + 1) * (j + 1);
    }

    int *recvbuf = (int *)malloc(counts[rank] * sizeof(int));

    int result = CustomScattervV1(
        sendbuf, counts, MPI_INT, recvbuf, root, MPI_COMM_WORLD);

    if (result == 0)
    {
        printf("Rank %d received (%d ints):", rank, counts[rank]);
        for (int j = 0; j < counts[rank]; j++)
            printf(" %d", recvbuf[j]);
        printf("\n");
    }
    else if (rank == 0)
        printf("Error: V1 requires a power-of-2 process count and root 0.\n");

    free(counts);
    free(offsets);
    free(recvbuf);
    if (rank == root) free(sendbuf);
    MPI_Finalize();
    return 0;
}
