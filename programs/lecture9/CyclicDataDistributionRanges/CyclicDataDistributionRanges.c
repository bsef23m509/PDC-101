#include <stdio.h> 
#include <mpi.h>
#include <stdlib.h>

void printRange(int rank, int n, int p) {
    int count = 0;
	printf("I'm process %d. I am processing these values: ", rank);
    for (int i = rank; i < n; i+=p) {
        count++;
        printf("%d ", i);
    }

    if (count == 0) {
        printf("No values");
    }
    printf("\n");
}

int main(int* argc, char* argv[]) {

	int size, rank, p_name_size;
	char p_name[MPI_MAX_PROCESSOR_NAME];

	MPI_Init(&argc, &argv);
	MPI_Comm_size(MPI_COMM_WORLD, &size);
	MPI_Comm_rank(MPI_COMM_WORLD, &rank);
	MPI_Get_processor_name(p_name, &p_name_size);

	int n = atoi(argv[1]);

    printRange(rank, n, size);


	MPI_Finalize();
	return 0;

}
