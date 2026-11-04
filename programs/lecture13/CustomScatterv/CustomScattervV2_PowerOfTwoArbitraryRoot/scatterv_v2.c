
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

/* sendcounts[i] = number of ints for real rank i.
   sendbuf at root laid out contiguously by rank order. */
int CustomScattervV2(const void *sendbuf, const int sendcounts[],
                     MPI_Datatype datatype, void *recvbuf,
                     int root, MPI_Comm comm)
{
    int rank, p;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &p);

    if (p < 2 || (p & (p - 1)) != 0 ||
        root < 0 || root >= p)
        return -1;

    int v = (rank - root + p) % p;

    /* Build offsets indexed by virtual rank. */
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
        for (int i = 0; i < p; i++)
        {
            int vi = (i - root + p) % p;
            for (int j = 0; j < sendcounts[i]; j++)
                work[v_offsets[vi] + j] = src[v_offsets[vi] + j];
        }
    }

    int distance = p / 2;

    while (distance >= 1)
    {
        if (v % (2 * distance) == 0)
        {
            int rv      = v + distance;
            int recv    = (rv + root) % p;
            int send_sz = v_offsets[rv + distance] - v_offsets[rv];
            MPI_Send(&work[v_offsets[rv]], send_sz, datatype, recv, 0, comm);
        }
        else if (v % (2 * distance) == distance)
        {
            int sv      = v - distance;
            int snd     = (sv + root) % p;
            int recv_sz = v_offsets[v + distance] - v_offsets[v];
            MPI_Recv(&work[v_offsets[v]], recv_sz, datatype, snd, 0, comm,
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

    if (argc != 2)
    {
        if (rank == 0)
            printf("Usage: mpirun -np P ./v2 <root>\n");
        MPI_Finalize();
        return 1;
    }

    int root = atoi(argv[1]);

    int *counts = (int *)malloc(p * sizeof(int));
    for (int i = 0; i < p; i++)
        counts[i] = i + 1;

    int *offsets = (int *)malloc((p + 1) * sizeof(int));
    offsets[0] = 0;
    for (int i = 0; i < p; i++)
        offsets[i + 1] = offsets[i] + counts[i];
    int total = offsets[p];

    /* sendbuf indexed by virtual rank order at root. */
    int *sendbuf = NULL;
    if (rank == root)
    {
        int *v_counts  = (int *)malloc(p * sizeof(int));
        int *v_offsets = (int *)malloc((p + 1) * sizeof(int));
        for (int vi = 0; vi < p; vi++)
            v_counts[vi] = counts[(vi + root) % p];
        v_offsets[0] = 0;
        for (int vi = 0; vi < p; vi++)
            v_offsets[vi + 1] = v_offsets[vi] + v_counts[vi];

        sendbuf = (int *)malloc(total * sizeof(int));
        for (int i = 0; i < p; i++)
        {
            int vi = (i - root + p) % p;
            for (int j = 0; j < counts[i]; j++)
                sendbuf[v_offsets[vi] + j] = (i + 1) * (j + 1);
        }
        free(v_counts);
        free(v_offsets);
    }

    int *recvbuf = (int *)malloc(counts[rank] * sizeof(int));

    int result = CustomScattervV2(
        sendbuf, counts, MPI_INT, recvbuf, root, MPI_COMM_WORLD);

    if (result == 0)
    {
        printf("Rank %d received (%d ints):", rank, counts[rank]);
        for (int j = 0; j < counts[rank]; j++)
            printf(" %d", recvbuf[j]);
        printf("\n");
    }
    else if (rank == 0)
        printf("Error: V2 requires a power-of-2 process count and valid root.\n");

    free(counts);
    free(offsets);
    free(recvbuf);
    if (rank == root) free(sendbuf);
    MPI_Finalize();
    return 0;
}
