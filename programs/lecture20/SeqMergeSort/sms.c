#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static void merge(const int *left, int left_count, const int *right,
                  int right_count, int *result)
{
    int i = 0, j = 0, k = 0;
    while (i < left_count && j < right_count)
    {
        if (left[i] <= right[j])
            result[k++] = left[i++];
        else
            result[k++] = right[j++];
    }
    while (i < left_count)
        result[k++] = left[i++];
    while (j < right_count)
        result[k++] = right[j++];
}

static void merge_sort(int *array, int count, int *temp)
{
    if (count < 2)
        return;

    int mid = count / 2;
    merge_sort(array, mid, temp);
    merge_sort(array + mid, count - mid, temp);
    merge(array, mid, array + mid, count - mid, temp);
    memcpy(array, temp, count * sizeof(int));
}

int main(int argc, char *argv[])
{
    int n = argc == 2 ? atoi(argv[1]) : 0;
    if (n <= 0)
    {
        printf("Usage: ./sms <n>\n");
        return 1;
    }

    int *array = malloc(n * sizeof(int));
    int *temp = malloc(n * sizeof(int));
    if (array == NULL || temp == NULL)
    {
        free(array);
        free(temp);
        return 1;
    }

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
    merge_sort(array, n, temp);
    clock_t end = clock();
    free(temp);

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
