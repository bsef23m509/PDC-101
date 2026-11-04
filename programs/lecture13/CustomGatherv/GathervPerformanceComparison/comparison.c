
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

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

    int *counts = (int *)malloc(p * sizeof(int));
    for (int i = 0; i < p; i++) counts[i] = i + 1;

    int *sendbuf = (int *)malloc(counts[rank] * sizeof(int));
    for (int j = 0; j < counts[rank]; j++)
        sendbuf[j] = (rank + 1) * (j + 1);

    int max_count = p;
    int *recvbuf  = (int *)calloc(max_count, sizeof(int));

    /* --- Custom gatherv (addition) --- */
    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();
    CustomGathervV3(sendbuf, counts[rank], MPI_INT, recvbuf, counts, root, MPI_COMM_WORLD);
    double custom_local = MPI_Wtime() - start;

    double custom_us;
    MPI_Allreduce(&custom_local, &custom_us, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    custom_us *= 1e6;

    /* --- MPI_Reduce over first element as reference --- */
    int local_val = sendbuf[0];
    int result_val = 0;
    for (int j = 0; j < max_count; j++) recvbuf[j] = 0;

    MPI_Barrier(MPI_COMM_WORLD);
    start = MPI_Wtime();
    MPI_Reduce(&local_val, &result_val, 1, MPI_INT, MPI_SUM, root, MPI_COMM_WORLD);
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
        printf("MPI_Reduce      = %.3f us\n", mpi_us);
        printf("CustomGathervV3 = %.3f us\n\n", custom_us);
        printf("Sp              = %.4f\n", Sp);
        printf("Efficiency Sp/p = %.6f\n", efficiency);
    }

    free(counts);
    free(sendbuf);
    free(recvbuf);
    MPI_Finalize();
    return 0;
}
