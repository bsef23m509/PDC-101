#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static int partition_values(int *array, int count, int pivot)
{
    int left = 0;
    for (int i = 0; i < count; i++)
    {
        if (array[i] < pivot)
        {
            int temp = array[left];
            array[left] = array[i];
            array[i] = temp;
            left++;
        }
    }
    return left;
}

static int partition(int *array, int count)
{
    int mid = count / 2;
    int pivot = array[mid];
    array[mid] = array[count - 1];
    int left = partition_values(array, count - 1, pivot);
    array[count - 1] = array[left];
    array[left] = pivot;
    return left;
}

static void quick_sort(int *array, int count)
{
    while (count > 1)
    {
        int left = partition(array, count);
        int right = count - left - 1;

        // Recurse on the smaller partition to limit stack use.
        if (left < right)
        {
            quick_sort(array, left);
            array += left + 1;
            count = right;
        }
        else
        {
            quick_sort(array + left + 1, right);
            count = left;
        }
    }
}

int main(int argc, char *argv[])
{
    int n = argc == 2 ? atoi(argv[1]) : 0;
    if (n <= 0)
    {
        printf("Usage: ./sqs <n>\n");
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
    quick_sort(array, n);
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
