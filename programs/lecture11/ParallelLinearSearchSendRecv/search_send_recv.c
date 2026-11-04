
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

int main(int argc, char *argv[]) {
    MPI_Init(&argc, &argv);

    int rank, p;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);

    if (argc < 2) {
        if (rank == 0)
            printf("Usage: mpirun -np P ./search_send_recv N [seed]\n");
        MPI_Finalize();
        return 1;
    }

    long long n = atoll(argv[1]);
    unsigned int seed = argc > 2 ? atoi(argv[2]) : time(NULL);

    if (n <= 0 || n > 2000000000LL) {
        if (rank == 0) printf("Invalid array size\n");
        MPI_Finalize();
        return 1;
    }

    long long len = n / p + (rank < n % p);
    long long start = rank * (n / p) +
                      (rank < n % p ? rank : n % p);

    int *array = NULL;
    int *local = malloc((len ? len : 1) * sizeof(int));
    int key = 0;
    long long count = 0;

    double sequential = 0, communication = 0;
    double computation = 0, total = 0;

    double total_start = MPI_Wtime();

    if (rank == 0) {
        double t = MPI_Wtime();

        array = malloc(n * sizeof(int));
        if (!array) MPI_Abort(MPI_COMM_WORLD, 1);

        srand(seed);
        for (long long i = 0; i < n; i++)
            array[i] = rand() % 100;

        key = array[rand() % n];
        sequential += MPI_Wtime() - t;
    }

    /* Distribute key and array sections. */
    double t = MPI_Wtime();

    if (rank == 0) {
        for (long long i = 0; i < len; i++)
            local[i] = array[start + i];

        for (int dest = 1; dest < p; dest++) {
            long long s = dest * (n / p) +
                          (dest < n % p ? dest : n % p);
            long long l = n / p + (dest < n % p);

            MPI_Send(&key, 1, MPI_INT, dest, 0, MPI_COMM_WORLD);
            MPI_Send(array + s, (int)l, MPI_INT, dest, 1,
                     MPI_COMM_WORLD);
        }
    } else {
        MPI_Recv(&key, 1, MPI_INT, 0, 0, MPI_COMM_WORLD,
                 MPI_STATUS_IGNORE);
        MPI_Recv(local, (int)len, MPI_INT, 0, 1, MPI_COMM_WORLD,
                 MPI_STATUS_IGNORE);
    }

    double distribution = MPI_Wtime() - t;
    sequential += distribution;
    communication += distribution;

    /* Search local section. */
    t = MPI_Wtime();

    for (long long i = 0; i < len; i++)
        if (local[i] == key) count++;

    computation = MPI_Wtime() - t;

    /* Collect partial counts and computation times. */
    t = MPI_Wtime();

    if (rank == 0) {
        double max_compute = computation;

        for (int src = 1; src < p; src++) {
            long long received_count;
            double received_time;

            MPI_Recv(&received_count, 1, MPI_LONG_LONG_INT, src, 2,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            MPI_Recv(&received_time, 1, MPI_DOUBLE, src, 3,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);

            count += received_count;
            if (received_time > max_compute)
                max_compute = received_time;
        }

        computation = max_compute;
    } else {
        MPI_Send(&count, 1, MPI_LONG_LONG_INT, 0, 2,
                 MPI_COMM_WORLD);
        MPI_Send(&computation, 1, MPI_DOUBLE, 0, 3,
                 MPI_COMM_WORLD);
    }

    double combine = MPI_Wtime() - t;
    sequential += combine;
    communication += combine;

    if (rank == 0) {
        total = MPI_Wtime() - total_start;

        const char *path = getenv("RESULTS_FILE");
        if (!path) path = "results.csv";

        FILE *f = fopen(path, "a");
        if (f) {
            fprintf(f, "1,%lld,%d,%.9f,%.9f,%.9f,%.9f\n",
                    n, p, sequential, computation,
                    communication, total);
            fclose(f);
        } else {
            perror("Could not open CSV");
        }

        printf("key: %d \n", key);
        printf("Count: %lli \n", count);
        printf("Sequential time: %.6f s\n", sequential);
        printf("Parallel computation: %.6f s\n", computation);
        printf("Communication time: %.6f s\n", communication);
        printf("Total runtime: %.6f s\n", total);

        free(array);
    }

    free(local);
    MPI_Finalize();
    return 0;
}
