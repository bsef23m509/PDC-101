
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char *argv[])
{
    if (argc != 3)
    {
        printf("Usage: %s <p> <r>\n", argv[0]);
        return 1;
    }

    int p = atoi(argv[1]);
    int r = atoi(argv[2]);

    if (p < 2 || (p & (p - 1)) != 0 || r != 0)
    {
        printf("Error: p must be a power of 2 and r must be 0.\n");
        return 1;
    }

    int distance = 1;
    int round = 1;

    while (distance < p)
    {
        printf("\nRound %d (distance = %d):\n", round, distance);

        for (int receiver = 0; receiver < p; receiver += 2 * distance)
            printf("%d -> %d\n", receiver + distance, receiver);

        distance *= 2;
        round++;
    }

    return 0;
}
