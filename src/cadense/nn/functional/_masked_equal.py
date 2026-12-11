import torch


# torch.equal doesn't support masked values yet
def masked_equal(a: torch.masked.MaskedTensor, b: torch.masked.MaskedTensor):
    a_mask = a.get_mask()
    b_mask = b.get_mask()
    return torch.equal(a_mask, b_mask) and torch.equal(a.get_data()[a_mask], b.get_data()[b_mask])
