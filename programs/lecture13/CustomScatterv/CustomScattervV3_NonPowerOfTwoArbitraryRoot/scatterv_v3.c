
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

/* sendcounts[i] = number of ints for real rank i (all processes pass same array).
   sendbuf at root is laid out in virtual-rank order. */
int CustomScattervV3(const void *sendbuf, const int sendcounts[],
                     MPI_Datatype datatype, void *recvbuf,
                     int root, MPI_Comm comm)
{
    int rank, p;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &p);

    if (p < 2 || root < 0 || root >= p)
        return -1;

    int v = (rank - root + p) % p;

    /* Build virtual-rank-indexed counts and offsets. */
    int *v_counts  = (int *)malloc(p * sizeof(int));
    int *v_offsets = (int *)malloc((p + 1) * sizeof(int));

    for (int vi = 0; vi < p; vi++)
        v_counts[vi] = sendcounts[(vi + root) % p];

    v_offsets[0] = 0;
    for (int vi = 0; vi < p; vi++)
        v_offsets[vi + 1] = v_offsets[vi] + v_counts[vi];
    int total = v_offsets[p];

    int *work = (int *)malloc(total * sizeof(int));

    if (rank == root)
    {
        const int *src = (const int *)sendbuf;
        int *r_offsets = (int *)malloc((p + 1) * sizeof(int));
        r_offsets[0] = 0;
        for (int i = 0; i < p; i++)
            r_offsets[i + 1] = r_offsets[i] + sendcounts[i];
        for (int i = 0; i < p; i++)
        {
            int vi = (i - root + p) % p;
            for (int j = 0; j < sendcounts[i]; j++)
                work[v_offsets[vi] + j] = src[r_offsets[i] + j];
        }
        free(r_offsets);
    }

    int max_distance = 1;
    while (max_distance <= (p - 1) / 2)
        max_distance *= 2;

    /* Scatter: broadcast-direction pairing (large distance first). */
    int distance = max_distance;

    while (distance >= 1)
    {
        int remainder = v % (2 * distance);

        if (remainder == 0)
        {
            int rv = v + distance;
            if (rv < p)
            {
                int receiver = (rv + root) % p;
                int end      = (rv + distance < p) ? rv + distance : p;
                int send_sz  = v_offsets[end] - v_offsets[rv];
                MPI_Send(&work[v_offsets[rv]], send_sz, datatype, receiver, 0, comm);
            }
        }
        else if (remainder == distance)
        {
            int sv      = v - distance;
            int sender  = (sv + root) % p;
            int end     = (v + distance < p) ? v + distance : p;
            int recv_sz = v_offsets[end] - v_offsets[v];
            MPI_Recv(&work[v_offsets[v]], recv_sz, datatype, sender, 0, comm,
                     MPI_STATUS_IGNORE);
        }

        distance /= 2;
    }

    int *dst = (int *)recvbuf;
    for (int j = 0; j < v_counts[v]; j++)
        dst[j] = work[v_offsets[v] + j];

    free(work);
    free(v_counts);
    free(v_offsets);
    return 0;
}

int main(int argc, char *argv[])
{
    MPI_Init(&argc, &argv);

    int rank, p;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);

    int root = (argc >= 2) ? atoi(argv[1]) : 0;

    /* Process i gets i+1 ints. sendbuf laid out in virtual-rank order. */
    int *counts = (int *)malloc(p * sizeof(int));
    for (int i = 0; i < p; i++)
        counts[i] = i + 1;

    /* Real-rank offsets for sendbuf (matches MPI_Scatterv). */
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

    int result = CustomScattervV3(
        sendbuf, counts, MPI_INT, recvbuf, root, MPI_COMM_WORLD);

    if (result == 0)
    {
        printf("Rank %d received (%d ints):", rank, counts[rank]);
        for (int j = 0; j < counts[rank]; j++)
            printf(" %d", recvbuf[j]);
        printf("\n");
    }
    else if (rank == 0)
        printf("Error: V3 requires p >= 2 and a valid root.\n");

    free(counts);
    free(offsets);
    free(recvbuf);
    if (rank == root) free(sendbuf);
    MPI_Finalize();
    return 0;
}
