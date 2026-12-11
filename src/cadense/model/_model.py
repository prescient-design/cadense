from typing import Callable, List, Tuple, Union

from torch import nn

from cadense import ModelingTask, ProteinBBTTangent
from cadense.model._multitrack_io import MultiTrackBlockInput


class MultiTrackModel(nn.Module):
    def __init__(
        self,
        mt_sequential: Callable,
        readout_block: Callable,
        num_mt_blocks: int,
    ):
        """MultiTrack model.

        TODO: update to make configurable

        Parameters
        ----------
        mt_sequential : MultiTrackSequential
            Callable MultiTrack sequential block for factory.
        readout_block : ReadoutBlockGenerative
            Callable Readout block for factory.
        num_mt_blocks : int
            Number of MultiTrack (and therefore readout) blocks.
        """
        super().__init__()
        self.mt_sequentials = nn.ModuleList([mt_sequential() for _ in range(num_mt_blocks)])
        self.readout_blocks = nn.ModuleList([readout_block() for _ in range(num_mt_blocks)])
        self.num_mt_blocks = num_mt_blocks

    def forward(
        self, mtb_input: MultiTrackBlockInput, task: ModelingTask, **kwargs
    ) -> List[Tuple[MultiTrackBlockInput, Union[ProteinBBTTangent, None]]]:
        outputs = []
        for mt_sequential, readout_block in zip(self.mt_sequentials, self.readout_blocks):
            mtb_input = mt_sequential(mtb_input)
            mtb_input, output = readout_block(mtb_input, task, **kwargs)
            outputs.append((mtb_input, output))

        return outputs
