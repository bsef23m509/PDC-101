
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

/* Process i sends sendcounts[i] ints; root accumulates with addition.
   Work buffer size = max(sendcounts), shorter arrays are zero-padded. */
int CustomGathervV1(const void *sendbuf, int sendcount,
                    MPI_Datatype datatype, void *recvbuf,
                    const int recvcounts[], int root, MPI_Comm comm)
{
    int rank, p;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &p);

    if (root != 0 || p < 2 || (p & (p - 1)) != 0)
        return -1;

    int max_count = 0;
    for (int i = 0; i < p; i++)
        if (recvcounts[i] > max_count) max_count = recvcounts[i];

    int *work = (int *)calloc(max_count, sizeof(int));
    int *temp = (int *)calloc(max_count, sizeof(int));
    const int *src = (const int *)sendbuf;

    for (int j = 0; j < sendcount; j++)
        work[j] = src[j];

    int distance = 1;

    while (distance < p)
    {
        if (rank % (2 * distance) == distance)
        {
            MPI_Send(work, max_count, datatype,
                     rank - distance, 0, comm);
            break;
        }
        else if (rank % (2 * distance) == 0)
        {
            MPI_Recv(temp, max_count, datatype,
                     rank + distance, 0, comm, MPI_STATUS_IGNORE);

            for (int j = 0; j < max_count; j++)
                work[j] += temp[j];
        }

        distance *= 2;
    }

    if (rank == root)
    {
        int *dst = (int *)recvbuf;
        for (int j = 0; j < max_count; j++)
            dst[j] = work[j];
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

    /* Process i contributes i+1 ints: {i+1, (i+1)*2, ...} */
    int *counts = (int *)malloc(p * sizeof(int));
    for (int i = 0; i < p; i++) counts[i] = i + 1;

    int *sendbuf = (int *)malloc(counts[rank] * sizeof(int));
    for (int j = 0; j < counts[rank]; j++)
        sendbuf[j] = (rank + 1) * (j + 1);

    int max_count = p;
    int *recvbuf  = (int *)calloc(max_count, sizeof(int));

    int result = CustomGathervV1(
        sendbuf, counts[rank], MPI_INT, recvbuf, counts, root, MPI_COMM_WORLD);

    if (result == 0)
    {
        if (rank == root)
        {
            printf("Root %d gathered (sum, %d elements):", root, max_count);
            for (int j = 0; j < max_count; j++)
                printf(" %d", recvbuf[j]);
            printf("\n");
        }
    }
    else if (rank == 0)
        printf("Error: V1 requires a power-of-2 process count and root 0.\n");

    free(counts);
    free(sendbuf);
    free(recvbuf);
    MPI_Finalize();
    return 0;
}
