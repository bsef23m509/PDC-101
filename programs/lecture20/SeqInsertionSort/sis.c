#include <stdio.h>
#include <stdlib.h>
#include <time.h>

int main(int argc, char *argv[])
{
    int n = argc == 2 ? atoi(argv[1]) : 0;
    if (n <= 0)
    {
        printf("Usage: ./sis <n>\n");
        return 1;
    }

    int *array = malloc(n * sizeof(int));
    if (array == NULL)
        return 1;

    srand(12345);
    for (int i = 0; i < n; i++)
        array[i] = rand() % 100;

    if (n <= 20)
    {
        printf("Initial array:");
        for (int i = 0; i < n; i++)
            printf(" %d", array[i]);
        printf("\n");
    }

    clock_t start = clock();
    for (int i = 1; i < n; i++)
    {
        int key = array[i];
        int j = i;
        while (j > 0 && array[j - 1] > key)
        {
            array[j] = array[j - 1];
            j--;
        }
        array[j] = key;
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
