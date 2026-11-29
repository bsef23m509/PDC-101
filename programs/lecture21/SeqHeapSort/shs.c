#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static void heapify(int *array, int count, int root)
{
    while (root < count / 2)
    {
        int child = 2 * root + 1;
        if (child + 1 < count && array[child + 1] > array[child])
            child++;
        if (array[root] >= array[child])
            break;

        int temp = array[root];
        array[root] = array[child];
        array[child] = temp;
        root = child;
    }
}

static void heap_sort(int *array, int count)
{
    for (int i = count / 2 - 1; i >= 0; i--)
        heapify(array, count, i);

    for (int i = count - 1; i > 0; i--)
    {
        int temp = array[0];
        array[0] = array[i];
        array[i] = temp;
        heapify(array, i, 0);
    }
}

int main(int argc, char *argv[])
{
    int n = argc == 2 ? atoi(argv[1]) : 0;
    if (n <= 0)
    {
        printf("Usage: ./shs <n>\n");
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
    heap_sort(array, n);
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
