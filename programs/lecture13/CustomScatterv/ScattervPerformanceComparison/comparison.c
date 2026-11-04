
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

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
                int end = (rv + distance < p) ? rv + distance : p;
                MPI_Send(&work[v_offsets[rv]], v_offsets[end] - v_offsets[rv],
                         datatype, receiver, 0, comm);
            }
        }
        else if (remainder == distance)
        {
            int sv = v - distance;
            int sender = (sv + root) % p;
            int end = (v + distance < p) ? v + distance : p;
            MPI_Recv(&work[v_offsets[v]], v_offsets[end] - v_offsets[v],
                     datatype, sender, 0, comm, MPI_STATUS_IGNORE);
        }
        distance /= 2;
    }

    int *dst = (int *)recvbuf;
    for (int j = 0; j < v_counts[v]; j++)
        dst[j] = work[v_offsets[v] + j];

    free(work); free(v_counts); free(v_offsets);
    return 0;
}

int main(int argc, char *argv[])
{
    MPI_Init(&argc, &argv);

    int rank, p;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);

    int root = (argc >= 2) ? atoi(argv[1]) : 0;

    int *counts = (int *)malloc(p * sizeof(int));
    for (int i = 0; i < p; i++) counts[i] = i + 1;

    /* Real-rank offsets (same layout as MPI_Scatterv displs). */
    int *displs = (int *)malloc((p + 1) * sizeof(int));
    displs[0] = 0;
    for (int i = 0; i < p; i++) displs[i + 1] = displs[i] + counts[i];
    int total = displs[p];

    int *sendbuf = NULL;
    if (rank == root)
    {
        sendbuf = (int *)malloc(total * sizeof(int));
        for (int i = 0; i < p; i++)
            for (int j = 0; j < counts[i]; j++)
                sendbuf[displs[i] + j] = (i + 1) * (j + 1);
    }

    int *recvbuf = (int *)malloc(counts[rank] * sizeof(int));

    /* --- Custom scatterv --- */
    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();
    CustomScattervV3(sendbuf, counts, MPI_INT, recvbuf, root, MPI_COMM_WORLD);
    double custom_local = MPI_Wtime() - start;

    double custom_us;
    MPI_Allreduce(&custom_local, &custom_us, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    custom_us *= 1e6;

    /* --- MPI_Scatterv (needs real-rank-ordered sendbuf) --- */
    int *mpi_sendbuf = NULL;
    if (rank == root)
    {
        mpi_sendbuf = (int *)malloc(total * sizeof(int));
        for (int i = 0; i < p; i++)
            for (int j = 0; j < counts[i]; j++)
                mpi_sendbuf[displs[i] + j] = (i + 1) * (j + 1);
    }
    for (int j = 0; j < counts[rank]; j++) recvbuf[j] = 0;

    MPI_Barrier(MPI_COMM_WORLD);
    start = MPI_Wtime();
    MPI_Scatterv(mpi_sendbuf, counts, displs, MPI_INT,
                 recvbuf, counts[rank], MPI_INT, root, MPI_COMM_WORLD);
    double mpi_local = MPI_Wtime() - start;

    double mpi_us;
    MPI_Allreduce(&mpi_local, &mpi_us, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    mpi_us *= 1e6;

    double Sp         = mpi_us / custom_us;
    double efficiency = Sp / p;

    if (rank == 0)
    {
        printf("p               = %d\n", p);
        printf("root            = %d\n\n", root);
        printf("MPI_Scatterv    = %.3f us\n", mpi_us);
        printf("CustomV3        = %.3f us\n\n", custom_us);
        printf("Sp              = %.4f\n", Sp);
        printf("Efficiency Sp/p = %.6f\n", efficiency);
    }

    free(counts); free(displs);
    free(recvbuf);
    if (rank == root) { free(sendbuf); free(mpi_sendbuf); }
    MPI_Finalize();
    return 0;
}
