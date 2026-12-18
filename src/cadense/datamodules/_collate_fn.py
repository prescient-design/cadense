import torch

from cadense import ModelingProblem, MPAnnT


def collate_fn(data_list: list[MPAnnT], schedule: list[int] = None) -> MPAnnT:
    """
    Collate function for batching MPAnnT objects.

    This function takes a list of MPAnnT objects (essentially tuples of ModelingProblem
    objects, annotation dictionaries and time steps) that are to be batched together. It
    pads the ProteinBBTs and the ModelingProblems to the maximum sequence length in the
    list plus one, makes a list of all the annotation dictionaries.
    The padding is done to ensure that all sequences in the batch have the same length.

    Parameters
    ----------
    data_list : list[MPAnnT]
        A list of ModelingProblem / Annotation / Timestep objects to be batched.
    schedule : list[int]
        A list of integers that represent the length buckets to be used for bucketing
        the sequences. If None, the sequences are not bucketed. Assumed to be sorted in
        ascending order.

    Returns
    -------
    MPAnnT
        A batch of MPAnnT objects, padded to the maximum sequence length in the batch,
        and a list of dictionaries
    """
    max_seq_len = max([data.mp.L for data in data_list])

    if schedule is not None:
        if any([not isinstance(sched, int) for sched in schedule]):
            raise ValueError("Schedule elements must be integers.")

        schedule = sorted(schedule)

        if max_seq_len > schedule[-1]:
            raise ValueError(
                f"Maximum sequence length {max_seq_len} is greater than the last "
                f"element in the schedule {schedule[-1]}."
            )
        for sched in schedule:
            if max_seq_len <= sched:
                max_seq_len = sched
                break

    return MPAnnT(
        mp=ModelingProblem.padded_concatenation(
            [data.mp for data in data_list],
            max_seq_len,
        ),
        annotations=[d.annotations for d in data_list],
        timestep=torch.cat([d.timestep for d in data_list], dim=0),
    )
