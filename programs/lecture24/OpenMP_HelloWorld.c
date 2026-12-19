#include<omp.h>
#include<stdio.h>
#include<stdlib.h>

int main(int argc, char* argv[]){
    char* num_threads_str = getenv("OMP_NUM_THREADS");
    int num_threads = 4;
    if(num_threads_str != NULL){
        num_threads=atoi(num_threads_str);
    }
    omp_set_num_threads(num_threads);
    #pragma omp parallel
    {
        int thread_id = omp_get_thread_num();
        printf("Hello from thread: %d\n",thread_id);
    }
    return 0;
}