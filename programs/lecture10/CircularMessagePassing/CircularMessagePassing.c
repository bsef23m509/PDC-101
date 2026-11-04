#include <stdio.h>
#include <mpi.h>
#include <stdlib.h>

int main(int argc, char *argv[])
{

    int rank, size;

    MPI_Init(&argc, &argv);+
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    srand(rank+1);

    int send_num = rand() % 10;
    MPI_Send(&send_num, 1, MPI_INT, (rank+1) % size, rank, MPI_COMM_WORLD);
    printf("Sent %d from process %d to %d\n", send_num, rank, (rank+1) % size);

    int recv_num;
    MPI_Status s;
    int prev = (rank - 1 + size) % size;
    MPI_Recv(&recv_num, 1, MPI_INT, prev, prev, MPI_COMM_WORLD, &s);
    printf("Received %d from process %d in process %d\n", recv_num, prev, rank);

    MPI_Finalize();
    return 0;
}
