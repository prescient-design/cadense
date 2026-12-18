import numpy as np
import torch

from cadense.extern.openfold.np.residue_constants import (
    atom_types,
    between_res_bond_length_c_n,
    between_res_bond_length_stddev_c_n,
    load_stereo_chemical_props,
    residue_atoms,
    resnames,
    van_der_waals_radius,
)

from ._scatter import scatter

# ---- precompute arrs to be used for af2 struct violation loss
residue_bonds, residue_virtual_bonds, residue_bond_angles = load_stereo_chemical_props()
tol_factor = 3

# -- bond length
bonds_np = dict()
bonds_np_bb = dict()  # bb only set
bonds_all_atoms_np = dict()
for resname, bonds in residue_bonds.items():
    if resname == "UNK":
        continue
    bonds_virtual = residue_virtual_bonds[resname]
    bonds = bonds + bonds_virtual
    # nprev = len(bonds)

    # need to keep all bonds to inform clash loss
    bonds_ = []
    bonds_bb = []
    bonds_all_atoms = []
    for bond in bonds:
        length_mask = False
        bonds_.append(
            (
                residue_atoms[resname].index(bond.atom1_name),
                residue_atoms[resname].index(bond.atom2_name),
                bond.length,
                tol_factor * bond.stddev,
                length_mask,  # whether to mask bond loss since unambiguous
            )
        )
        bonds_all_atoms.append(
            (
                atom_types.index(bond.atom1_name),
                atom_types.index(bond.atom2_name),
                bond.length,
                tol_factor * bond.stddev,
            )
        )

    # print(resname, len(bonds_), nprev)
    bonds_np[resname] = tuple([np.asarray(x) for x in zip(*bonds_)])
    bonds_all_atoms_np[resname] = tuple([np.asarray(x) for x in zip(*bonds_all_atoms)])


# -- bond angle
# (idx1, idx2, idx3, mid, tol)
# idx2 is the middle atom
bond_angles_np = dict()
bond_angles_all_atoms_np = dict()
for resname, bond_angles in residue_bond_angles.items():
    if resname == "UNK":
        continue
    bond_angles_ = []
    bond_angles_all_atoms = []
    # nprev = len(bond_angles)
    for bond in bond_angles:
        cosa = np.cos(bond.angle_rad)
        cosap = np.cos(bond.angle_rad + tol_factor * bond.stddev)
        cosan = np.cos(bond.angle_rad - tol_factor * bond.stddev)
        mid = (cosan + cosap) / 2.0
        tol = np.abs(cosan - mid)

        bond_angles_all_atoms.append(
            (
                atom_types.index(bond.atom1_name),
                atom_types.index(bond.atom2_name),
                atom_types.index(bond.atom3name),
                mid,
                tol,
            )
        )

        bond_angles_.append(
            (
                residue_atoms[resname].index(bond.atom1_name),
                residue_atoms[resname].index(bond.atom2_name),
                residue_atoms[resname].index(bond.atom3name),
                mid,
                tol,
            )
        )
    # print(resname, len(bond_angles_), nprev)
    bond_angles_np[resname] = tuple([np.asarray(x) for x in zip(*bond_angles_)])
    bond_angles_all_atoms_np[resname] = tuple([np.asarray(x) for x in zip(*bond_angles_all_atoms)])

# clash
atom_width_np = {
    resname: np.asarray([van_der_waals_radius[atom[0]] for atom in atoms]) for resname, atoms in residue_atoms.items()
}


def mask_atoms_with_large_dev(pos, mask, resids, eps=1e-8, thres=0.1):
    """Mask atoms with large dev.

    Args
        thres: how much loss to tolerate for masking
    """
    bond_loss, angle_loss = torch.zeros_like(mask), torch.zeros_like(mask)
    nres = len(pos)

    for resid in range(20):
        ires = resids == resid
        nres = ires.sum()
        if nres == 0:
            continue

        resname = resnames[resid]

        # bond
        i1, i2, mid, tol = [torch.from_numpy(x).to(pos.device) for x in bonds_all_atoms_np[resname]]
        mid = mid[None, :].repeat(nres, 1)
        tol = tol[None, :].repeat(nres, 1)
        dist = ((pos[ires][:, i1] - pos[ires][:, i2]).square() + eps).sum(-1).sqrt()
        loss = ((dist - mid).abs() - tol).clamp(min=0)  # dim [nres, nbonds]
        # mask
        loss = mask[ires][:, i1] * mask[ires][:, i2] * loss
        # collect loss
        loss1 = scatter(loss, i1, dim=1, dim_size=mask.size()[1])
        loss2 = scatter(loss, i2, dim=1, dim_size=mask.size()[1])
        bond_loss[ires] = loss1 + loss2

        # angle
        i1, i2, i3, mid, tol = [torch.from_numpy(x).to(pos.device) for x in bond_angles_all_atoms_np[resname]]
        mid = mid[None, :].repeat(nres, 1)
        tol = tol[None, :].repeat(nres, 1)
        v1 = pos[ires][:, i1] - pos[ires][:, i2]
        v2 = pos[ires][:, i3] - pos[ires][:, i2]
        norm = ((v1.square().sum(-1) + eps) * (v2.square().sum(-1) + eps)).sqrt()
        cosa_pred = (v1 * v2).sum(-1) / norm
        loss = ((mid - cosa_pred).abs() - tol).clamp(min=0)
        # mask
        mask_angle = mask[ires][:, i1] * mask[ires][:, i2] * mask[ires][:, i3]
        loss = loss * mask_angle
        # collect loss
        loss1 = scatter(loss, i1, dim=1, dim_size=mask.size()[1])
        loss2 = scatter(loss, i2, dim=1, dim_size=mask.size()[1])
        loss3 = scatter(loss, i3, dim=1, dim_size=mask.size()[1])
        angle_loss[ires] = loss1 + loss2 + loss3

    mask = mask * (bond_loss < thres) * (angle_loss < thres)

    return mask, bond_loss, angle_loss


def collate_fn(x):
    return ListData(x)


class ListData:
    def __init__(self, data):
        super(ListData, self).__init__()
        self.data = data

    def to(self, device):
        self.data = [x.to(device) for x in self.data]
        return self

    def __getitem__(self, idx):
        return self.data[idx]

    def __len__(self):
        return len(self.data)


def get_peptide_bond_lengths(resname):
    c_n = between_res_bond_length_c_n[0] if resname != "PRO" else between_res_bond_length_c_n[1]
    c_n_stddev = between_res_bond_length_stddev_c_n[0] if resname != "PRO" else between_res_bond_length_stddev_c_n[1]

    return c_n, c_n_stddev
