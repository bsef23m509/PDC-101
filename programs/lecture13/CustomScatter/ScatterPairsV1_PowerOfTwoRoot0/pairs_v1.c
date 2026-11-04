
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

    /* Scatter uses same pairing direction as broadcast (root outward).
       Root sends different chunks along each path. */
    int distance = p / 2;
    int round = 1;

    while (distance >= 1)
    {
        printf("\nRound %d (distance = %d):\n", round, distance);

        for (int sender = 0; sender < p; sender += 2 * distance)
            printf("%d -> %d\n", sender, sender + distance);

        distance /= 2;
        round++;
    }

    return 0;
}
