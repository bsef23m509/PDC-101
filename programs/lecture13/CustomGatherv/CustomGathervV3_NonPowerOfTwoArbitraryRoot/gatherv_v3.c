
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

/* Each process sends sendcount ints; root accumulates with addition.
   Work buffer = max(recvcounts), shorter contributions are zero-padded. */
int CustomGathervV3(const void *sendbuf, int sendcount,
                    MPI_Datatype datatype, void *recvbuf,
                    const int recvcounts[], int root, MPI_Comm comm)
{
    int rank, p;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &p);

    if (p < 2 || root < 0 || root >= p)
        return -1;

    int max_count = 0;
    for (int i = 0; i < p; i++)
        if (recvcounts[i] > max_count) max_count = recvcounts[i];

    int *work = (int *)calloc(max_count, sizeof(int));
    int *temp = (int *)calloc(max_count, sizeof(int));
    const int *src = (const int *)sendbuf;

    for (int j = 0; j < sendcount; j++)
        work[j] = src[j];

    int v = (rank - root + p) % p;

    int max_distance = 1;
    while (max_distance <= (p - 1) / 2)
        max_distance *= 2;

    /* Gatherv: same pairing as reduce (small distance first). */
    int distance = 1;

    while (distance <= max_distance)
    {
        int remainder = v % (2 * distance);

        if (remainder == distance)
        {
            int receiver_v = v - distance;
            int receiver   = (receiver_v + root) % p;
            MPI_Send(work, max_count, datatype, receiver, 0, comm);
            break;
        }
        else if (remainder == 0)
        {
            int sender_v = v + distance;
            if (sender_v < p)
            {
                int sender = (sender_v + root) % p;
                MPI_Recv(temp, max_count, datatype, sender, 0, comm,
                         MPI_STATUS_IGNORE);

                for (int j = 0; j < max_count; j++)
                    work[j] += temp[j];
            }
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

    int root = (argc >= 2) ? atoi(argv[1]) : 0;

    /* Process i contributes i+1 ints: {i+1, (i+1)*2, ...} */
    int *counts = (int *)malloc(p * sizeof(int));
    for (int i = 0; i < p; i++) counts[i] = i + 1;

    int *sendbuf = (int *)malloc(counts[rank] * sizeof(int));
    for (int j = 0; j < counts[rank]; j++)
        sendbuf[j] = (rank + 1) * (j + 1);

    int max_count = p;
    int *recvbuf  = (int *)calloc(max_count, sizeof(int));

    int result = CustomGathervV3(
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
        printf("Error: V3 requires p >= 2 and a valid root.\n");

    free(counts);
    free(sendbuf);
    free(recvbuf);
    MPI_Finalize();
    return 0;
}
