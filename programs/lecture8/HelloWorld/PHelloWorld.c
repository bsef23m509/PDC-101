#include <stdio.h>
#include <mpi.h>
#include <sched.h>

int main(int* argc, char* argv[]) {

int size, rank, p_name_size;
char p_name[MPI_MAX_PROCESSOR_NAME];

MPI_Init(&argc, &argv);
MPI_Comm_size(MPI_COMM_WORLD, &size);
MPI_Comm_rank(MPI_COMM_WORLD, &rank);
MPI_Get_processor_name(p_name, &p_name_size);

int core = sched_getcpu();

printf("There are %d processes. Hello World from Process No.: %d. I am running on %s processor and core %d\n", size, rank, p_name, core);


MPI_Finalize();
return 0;


}
