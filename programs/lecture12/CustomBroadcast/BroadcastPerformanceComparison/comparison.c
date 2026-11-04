
#include <stdio.h>
#include <mpi.h>

int CustomBroadcastV3(void *buffer, int count,
                      MPI_Datatype datatype, int root,
                      MPI_Comm comm)
{
    int rank, p;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &p);

    if (p < 2 || root < 0 || root >= p)
        return -1;

    int v = (rank - root + p) % p;

    int distance = 1;
    while (distance <= (p - 1) / 2)
        distance *= 2;

    while (distance >= 1)
    {
        int remainder = v % (2 * distance);

        if (remainder == 0)
        {
            int receiver_v = v + distance;
            if (receiver_v < p)
            {
                int receiver = (receiver_v + root) % p;
                MPI_Send(buffer, count, datatype, receiver, 0, comm);
            }
        }
        else if (remainder == distance)
        {
            int sender_v = v - distance;
            int sender   = (sender_v + root) % p;
            MPI_Recv(buffer, count, datatype, sender, 0, comm,
                     MPI_STATUS_IGNORE);
        }

        distance /= 2;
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

    /* --- Custom V3 --- */
    if (rank == root) { data[0]=100; data[1]=200; data[2]=300; data[3]=400; }
    else              { data[0]=0;   data[1]=0;   data[2]=0;   data[3]=0;   }

    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();
    CustomBroadcastV3(data, 4, MPI_INT, root, MPI_COMM_WORLD);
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

    /* Sp = MPI_Bcast / CustomV3
       Efficiency = Sp / p */
    double Sp         = mpi_us / custom_us;
    double efficiency = Sp / p;

    if (rank == 0)
    {
        printf("p              = %d\n", p);
        printf("root           = %d\n\n", root);
        printf("MPI_Bcast      = %.3f us\n", mpi_us);
        printf("CustomV3       = %.3f us\n\n", custom_us);
        printf("Sp             = %.4f\n", Sp);
        printf("Efficiency Sp/p= %.6f\n", efficiency);
    }

    MPI_Finalize();
    return 0;
}
