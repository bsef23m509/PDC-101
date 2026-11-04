
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

int CustomScatterV3(const void *sendbuf, int count,
                    MPI_Datatype datatype, void *recvbuf,
                    int root, MPI_Comm comm)
{
    int rank, p;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &p);

    if (p < 2 || root < 0 || root >= p)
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
                int num = (rv + distance < p) ? distance : (p - rv);
                MPI_Send(&work[rv * count], num * count, datatype, receiver, 0, comm);
            }
        }
        else if (remainder == distance)
        {
            int sv     = v - distance;
            int sender = (sv + root) % p;
            int num    = (v + distance < p) ? distance : (p - v);
            MPI_Recv(&work[v * count], num * count, datatype, sender, 0, comm,
                     MPI_STATUS_IGNORE);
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

    int root = (argc >= 2) ? atoi(argv[1]) : 0;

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

    /* --- Custom V3 scatter --- */
    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();
    CustomScatterV3(sendbuf, 4, MPI_INT, recvbuf, root, MPI_COMM_WORLD);
    double custom_local = MPI_Wtime() - start;

    double custom_us;
    MPI_Allreduce(&custom_local, &custom_us, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    custom_us *= 1e6;

    /* --- MPI_Scatter --- */
    for (int j = 0; j < 4; j++) recvbuf[j] = 0;

    MPI_Barrier(MPI_COMM_WORLD);
    start = MPI_Wtime();
    MPI_Scatter(sendbuf, 4, MPI_INT, recvbuf, 4, MPI_INT, root, MPI_COMM_WORLD);
    double mpi_local = MPI_Wtime() - start;

    double mpi_us;
    MPI_Allreduce(&mpi_local, &mpi_us, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    mpi_us *= 1e6;

    double Sp         = mpi_us / custom_us;
    double efficiency = Sp / p;

    if (rank == 0)
    {
        printf("p              = %d\n", p);
        printf("root           = %d\n\n", root);
        printf("MPI_Scatter    = %.3f us\n", mpi_us);
        printf("CustomV3       = %.3f us\n\n", custom_us);
        printf("Sp             = %.4f\n", Sp);
        printf("Efficiency Sp/p= %.6f\n", efficiency);
    }

    if (rank == root) free(sendbuf);
    MPI_Finalize();
    return 0;
}
