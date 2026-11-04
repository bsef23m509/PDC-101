
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>

/* Custom Broadcast V3: arbitrary p and arbitrary root */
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

                MPI_Send(buffer, count, datatype,
                         receiver, 0, comm);
            }
        }
        else if (remainder == distance)
        {
            int sender_v = v - distance;
            int sender = (sender_v + root) % p;

            MPI_Recv(buffer, count, datatype,
                     sender, 0, comm,
                     MPI_STATUS_IGNORE);
        }

        distance /= 2;
    }

    return 0;
}

/* Fill the root's buffer with predictable data */
void fill_buffer(unsigned char *buffer, int bytes)
{
    for (int i = 0; i < bytes; i++)
        buffer[i] = (unsigned char)((i * 31 + 7) % 256);
}

/* Check whether the broadcast data is correct */
int check_buffer(unsigned char *buffer, int bytes)
{
    for (int i = 0; i < bytes; i++)
    {
        if (buffer[i] != (unsigned char)((i * 31 + 7) % 256))
            return 0;
    }

    return 1;
}

int main(int argc, char *argv[])
{
    MPI_Init(&argc, &argv);

    int rank, p;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);

    if (argc < 2 || argc > 3 || p < 2)
    {
        if (rank == 0)
        {
            printf("Usage: mpirun -np P ./compare <root> [iterations]\n");
            printf("P must be >= 2.\n");
        }

        MPI_Finalize();
        return 1;
    }

    int root = atoi(argv[1]);
    int iterations = (argc == 3) ? atoi(argv[2]) : 100;

    if (root < 0 || root >= p || iterations < 1)
    {
        if (rank == 0)
            printf("Error: invalid root or iteration count.\n");

        MPI_Finalize();
        return 1;
    }

    /* Message sizes in bytes */
    int sizes[] = {
        1, 8, 64, 256, 1024, 4096,
        16384, 65536, 262144, 1048576
    };

    int number_of_sizes = sizeof(sizes) / sizeof(sizes[0]);

    FILE *file = NULL;

    if (rank == 0)
    {
        file = fopen("broadcast_comparison.csv", "w");

        if (file == NULL)
        {
            printf("Error: cannot create CSV file.\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        fprintf(file,
                "Processes,Root,MessageBytes,Iterations,"
                "CustomV3_Avg_us,MPI_Bcast_Avg_us,Speedup\n");

        printf("Processes: %d, Root: %d, Iterations: %d\n",
               p, root, iterations);
        printf("Running broadcast performance tests...\n\n");
    }

    for (int s = 0; s < number_of_sizes; s++)
    {
        int bytes = sizes[s];

        unsigned char *buffer = malloc((size_t)bytes);

        if (buffer == NULL)
        {
            printf("Rank %d: memory allocation failed.\n", rank);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        if (rank == root)
            fill_buffer(buffer, bytes);
        else
            memset(buffer, 0, (size_t)bytes);

        /* Time custom V3 */
        MPI_Barrier(MPI_COMM_WORLD);
        double start = MPI_Wtime();

        for (int i = 0; i < iterations; i++)
        {
            if (CustomBroadcastV3(
                    buffer, bytes, MPI_BYTE, root,
                    MPI_COMM_WORLD) != 0)
            {
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
        }

        double custom_local = MPI_Wtime() - start;
        double custom_max;

        MPI_Allreduce(&custom_local, &custom_max, 1,
                      MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

        int custom_ok = check_buffer(buffer, bytes);
        int all_custom_ok;

        MPI_Allreduce(&custom_ok, &all_custom_ok, 1,
                      MPI_INT, MPI_MIN, MPI_COMM_WORLD);

        if (!all_custom_ok)
        {
            if (rank == 0)
                printf("Custom V3 verification failed at %d bytes.\n",
                       bytes);

            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        /* Restore initial conditions for native MPI_Bcast */
        if (rank == root)
            fill_buffer(buffer, bytes);
        else
            memset(buffer, 0, (size_t)bytes);

        /* Time native MPI_Bcast */
        MPI_Barrier(MPI_COMM_WORLD);
        start = MPI_Wtime();

        for (int i = 0; i < iterations; i++)
        {
            MPI_Bcast(buffer, bytes, MPI_BYTE,
                      root, MPI_COMM_WORLD);
        }

        double mpi_local = MPI_Wtime() - start;
        double mpi_max;

        MPI_Allreduce(&mpi_local, &mpi_max, 1,
                      MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

        int mpi_ok = check_buffer(buffer, bytes);
        int all_mpi_ok;

        MPI_Allreduce(&mpi_ok, &all_mpi_ok, 1,
                      MPI_INT, MPI_MIN, MPI_COMM_WORLD);

        if (!all_mpi_ok)
        {
            if (rank == 0)
                printf("MPI_Bcast verification failed at %d bytes.\n",
                       bytes);

            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        /* Convert total batch time to average microseconds */
        double custom_us = custom_max * 1e6 / iterations;
        double mpi_us = mpi_max * 1e6 / iterations;
        double speedup = custom_us / mpi_us;

        if (rank == 0)
        {
            printf("%8d bytes | Custom V3: %10.3f us"
                   " | MPI_Bcast: %10.3f us\n",
                   bytes, custom_us, mpi_us);

            fprintf(file, "%d,%d,%d,%d,%.6f,%.6f,%.6f\n",
                    p, root, bytes, iterations,
                    custom_us, mpi_us, speedup);
            fflush(file);
        }

        free(buffer);
    }

    if (rank == 0)
    {
        fclose(file);
        printf("\nResults saved to broadcast_comparison.csv\n");
    }

    MPI_Finalize();
    return 0;
}
