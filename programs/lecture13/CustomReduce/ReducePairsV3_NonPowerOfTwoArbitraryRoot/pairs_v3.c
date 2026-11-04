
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

    if (p < 2 || r < 0 || r >= p)
    {
        printf("Error: p must be >= 2 and 0 <= r < p.\n");
        return 1;
    }

    /* Find the largest power of 2 that fits */
    int max_distance = 1;
    while (max_distance <= (p - 1) / 2)
        max_distance *= 2;

    int distance = 1;
    int round = 1;

    while (distance <= max_distance)
    {
        printf("\nRound %d (distance = %d):\n", round, distance);

        for (int sender_v = distance; sender_v < p;
             sender_v += 2 * distance)
        {
            int receiver_v = sender_v - distance;

            int sender   = (sender_v + r) % p;
            int receiver = (receiver_v + r) % p;

            printf("%d -> %d\n", sender, receiver);
        }

        distance *= 2;
        round++;
    }

    return 0;
}
