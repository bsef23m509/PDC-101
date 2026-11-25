#include <stdio.h>
#include <stdlib.h>
#include <time.h>

int main(int argc, char *argv[])
{
    int n = argc == 2 ? atoi(argv[1]) : 0;
    if (n <= 0)
    {
        printf("Usage: ./seq <n>\n");
        return 1;
    }

    int *array = malloc(n * sizeof(int));
    if (array == NULL)
        return 1;

    srand(12345);
    for (int i = 0; i < n; i++)
        array[i] = rand() % 100;

    clock_t start = clock();
    for (int i = 0; i < n - 1; i++)
    {
        int min = i;
        for (int j = i + 1; j < n; j++)
        {
            if (array[j] < array[min])
                min = j;
        }

        if (min != i)
        {
            int temp = array[i];
            array[i] = array[min];
            array[min] = temp;
        }
    }
    clock_t end = clock();

    for (int i = 1; i < n; i++)
    {
        if (array[i - 1] > array[i])
        {
            fprintf(stderr, "Sorting failed.\n");
            free(array);
            return 1;
        }
    }

    if (n <= 20)
    {
        printf("Sorted array:");
        for (int i = 0; i < n; i++)
            printf(" %d", array[i]);
        printf("\n");
    }

    printf("Sequential time (ts): %.9f seconds\n",
           (double)(end - start) / CLOCKS_PER_SEC);
    free(array);
    return 0;
}
