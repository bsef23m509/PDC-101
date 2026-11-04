#include <stdio.h> 
#include <mpi.h>
#include <stdlib.h>

void printRange(int rank, int block_size, int start, int end) {

	if (block_size == 0) {
		printf("I'm process %d. I am processing 0 values \n", rank);
		return;
	} else if (block_size == 1) {
		printf("I'm process %d. I am processing 1 value: %d \n", rank, start);
		return;
	}

	printf("I'm process %d. I am processing %d values from %d to %d \n", rank, block_size, start, end);
}

int main(int* argc, char* argv[]) {

	int size, rank, p_name_size;
	char p_name[MPI_MAX_PROCESSOR_NAME];

	MPI_Init(&argc, &argv);
	MPI_Comm_size(MPI_COMM_WORLD, &size);
	MPI_Comm_rank(MPI_COMM_WORLD, &rank);
	MPI_Get_processor_name(p_name, &p_name_size);

	int n = atoi(argv[1]);

	if (n < size) {
		if (rank < n) {
			printRange(rank, 1, rank, 0);
		} else {
			printRange(rank, 0, 0, 0);
		}
		return 0;
	}

	int block_size = n/size, last_block_size = n - (block_size*(size-1));

	if (last_block_size - size + 1 > 0) {
		block_size += 1;
		last_block_size -= (size - 1);
	}

	int start = rank * block_size, end = start+block_size-1;

	if (rank == size-1) { 
		start = rank * block_size;
		end = start+last_block_size-1;
		// printf("%d %d %d %d %d \n", last_block_size - size, block_size, last_block_size, start, end);
		printRange(rank, last_block_size, start, end);
	} else {
		printRange(rank, block_size, start, end);
	}


	MPI_Finalize();
	return 0;

}
