
#include <stdio.h>
#include <mpi.h>

int CustomHypercubeBroadcastV3(void *buffer, int count,
                                MPI_Datatype datatype, int root,
                                MPI_Comm comm)
{
    int rank, p;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &p);

    if (p < 2 || root < 0 || root >= p)
        return -1;

    int v = (rank - root + p) % p;

    int d = 0;
    while ((1 << d) < p) d++;

    for (int k = 0; k < d; k++)
    {
        int bit = 1 << k;

        if (v < bit)
        {
            int receiver_v = v | bit;
            if (receiver_v < p)
            {
                int receiver = (receiver_v + root) % p;
                MPI_Send(buffer, count, datatype, receiver, 0, comm);
            }
        }
        else if (v >= bit && v < 2 * bit)
        {
            int sender = ((v ^ bit) + root) % p;
            MPI_Recv(buffer, count, datatype, sender, 0, comm,
                     MPI_STATUS_IGNORE);
        }
    }

    return 0;
}

int main(int argc, char *argv[])
{
    MPI_Init(&argc, &argv);

    int rank, p;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);

    int root = (argc >= 2) ? atoi(argv[1]) : 0;

    int data[4];

    /* --- Custom Hypercube V3 --- */
    if (rank == root) { data[0]=100; data[1]=200; data[2]=300; data[3]=400; }
    else              { data[0]=0;   data[1]=0;   data[2]=0;   data[3]=0;   }

    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();
    CustomHypercubeBroadcastV3(data, 4, MPI_INT, root, MPI_COMM_WORLD);
    double custom_local = MPI_Wtime() - start;

    double custom_us;
    MPI_Allreduce(&custom_local, &custom_us, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    custom_us *= 1e6;

    /* --- MPI_Bcast --- */
    if (rank == root) { data[0]=100; data[1]=200; data[2]=300; data[3]=400; }
    else              { data[0]=0;   data[1]=0;   data[2]=0;   data[3]=0;   }

    MPI_Barrier(MPI_COMM_WORLD);
    start = MPI_Wtime();
    MPI_Bcast(data, 4, MPI_INT, root, MPI_COMM_WORLD);
    double mpi_local = MPI_Wtime() - start;

    double mpi_us;
    MPI_Allreduce(&mpi_local, &mpi_us, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    mpi_us *= 1e6;

    double Sp         = mpi_us / custom_us;
    double efficiency = Sp / p;

    if (rank == 0)
    {
        printf("p                 = %d\n", p);
        printf("root              = %d\n\n", root);
        printf("MPI_Bcast         = %.3f us\n", mpi_us);
        printf("CustomHypercubeV3 = %.3f us\n\n", custom_us);
        printf("Sp                = %.4f\n", Sp);
        printf("Efficiency Sp/p   = %.6f\n", efficiency);
    }

    MPI_Finalize();
    return 0;
}
