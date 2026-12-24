"""The chats of test_random_events_in_any_order, in the order they are submitted."""
import random

BEGINNING = [152, 242, 144, 176, 155, 121, 224, 227, 149, 14, 34, 168, 179, 221, 110, 11, 49]


def submitted(seed, workers=2):
    """Prompts and limits. After the first kill the numbers depend on how many workers were alive."""
    rng, chats, open_chats = random.Random(seed), [], 0
    for _ in range(40):
        event = rng.choices(["submit", "close", "kill", "freeze", "backup", "bad"], [12, 3, 3, 0.5, 0.5, 1])[0]
        if event == "submit":
            for _ in range(rng.randrange(1, 9)):
                prompt = [rng.randrange(256) for _ in range(rng.randrange(1, 40))]
                chats.append((prompt, rng.randrange(1, 60)))
                rng.randrange(3)
                open_chats += 1
        elif event == "close" and open_chats:
            rng.randrange(open_chats)
            open_chats -= 1
        elif event == "kill":
            rng.choice(range(workers))
        rng.random()
    return chats
