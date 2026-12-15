
# %%
def get_pair_counts(ids: list[int]) -> dict[tuple[int, int], int]:
    counts = {}
    for a, b in zip(ids, ids[1:]):
        counts[(a,b)] = counts.get((a,b), 0) + 1
    return counts

def merge_pair(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    new_ids = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
            new_ids.append(new_id)
            i += 2
        else:
            new_ids.append(ids[i])
            i += 1
    return new_ids

if __name__ == "main":
    counts = get_pair_counts([7,1,2,7,7,7,1])
    print(counts)
    print(max(counts, key=counts.get))
    ids = [7,1,2,7,7,7,1]
    print(merge_pair(ids, (7,1), 8) )