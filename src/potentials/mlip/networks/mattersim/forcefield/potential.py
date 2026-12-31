# Adapted for CANVAS without external calculators. See package LICENSE.txt.
"""MatterSim M3GNet strain derivatives, adapted for local inference."""
from typing import Dict, List, Optional

import torch
from canvas.potentials.mlip.networks.mattersim.forcefield.m3gnet.m3gnet import M3Gnet

GPa = 1 / 160.21766208


class Potential(torch.nn.Module):
    """Use only the local checkpoint and gradient path."""

    def __init__(self, model, device):
        super().__init__()
        self.model = model
        self.device = device
        self.model_name = "m3gnet"

    @classmethod
    def from_checkpoint(cls, load_path, device):
        checkpoint = torch.load(load_path, map_location=device, weights_only=False)
        if checkpoint["model_name"] != "m3gnet":
            raise ValueError("Expected M3Gnet weights")
        model = M3Gnet(device=device, **checkpoint["model_args"]).to(device)
        state = dict(checkpoint["model"])
        # Older checkpoints omit the fixed analytic basis coefficients.
        if "sbf.coef" in model.state_dict():
            state.setdefault("sbf.coef", model.sbf.coef)
        from canvas.potentials.precision import match_checkpoint_dtype
        match_checkpoint_dtype(model, state)
        model.load_state_dict(state)
        return cls(model.eval(), device)

    def forward(
        self,
        input: Dict[str, torch.Tensor],
        include_forces: bool = True,
        include_stresses: bool = True,
        dataset_idx: int = -1,
    ) -> Dict[str, torch.Tensor]:
        """
        get energy, force and stress from a list of graph
        Args:
            input: a dictionary contains all necessary info.
                   The `batch_to_dict` method could convert a graph_batch from
                   pyg dataloader to the input dictionary.
            include_forces (bool): whether to include force
            include_stresses (bool): whether to include stress
            dataset_idx (int): used for multi-head model, set to -1 by default
        Returns:
            results: a dictionary, which consists of energies,
                     forces and stresses
        """
        output = {}
        if self.model_name == "graphormer" or self.model_name == "geomformer":
            raise NotImplementedError
        else:
            # AOTI fast path: energy/forces/stresses already computed in the
            # compiled artifact — skip strain setup and autograd.
            if getattr(self.model, "_is_aoti", False):
                if include_forces and not getattr(self.model, "include_forces", True):
                    raise RuntimeError(
                        "Forces were requested but the AOTI-compiled model "
                        "was built with include_forces=False. Recompile with "
                        "include_forces=True or use the eager model."
                    )
                if include_stresses and not getattr(
                    self.model, "include_stresses", True
                ):
                    raise RuntimeError(
                        "Stresses were requested but the AOTI-compiled model "
                        "was built with include_stresses=False. Recompile "
                        "with include_stresses=True or use the eager model."
                    )
                result = self.model.forward(input, dataset_idx)
                output["energies"] = output["total_energy"] = result["total_energy"]
                if include_forces:
                    output["forces"] = result["forces"]
                if include_stresses:
                    output["stresses"] = result["stresses"]
                return output

            # Save reference to original tensor before any reassignment
            original_atom_pos = input["atom_pos"]
            original_pos_requires_grad = original_atom_pos.requires_grad
            strain = torch.zeros_like(input["cell"])
            volume = torch.linalg.det(input["cell"])
            try:
                if include_forces is True:
                    input["atom_pos"].requires_grad_(True)
                if include_stresses is True:
                    strain.requires_grad_(True)
                    input["cell"] = torch.matmul(
                        input["cell"],
                        (torch.eye(3, device=self.device)[None, ...] + strain),
                    )
                    strain_augment = strain[input["batch"]]
                    input["atom_pos"] = torch.einsum(
                        "bi, bij -> bj",
                        input["atom_pos"],
                        (torch.eye(3, device=self.device)[None, ...] + strain_augment),
                    )
                    volume = torch.linalg.det(input["cell"])

                energies = self.model.forward(input, dataset_idx)
                output["energies"] = output["total_energy"] = energies

                grad_outputs: List[Optional[torch.Tensor]] = []
                # Only take first derivative if only force is required
                if include_forces is True and include_stresses is False:
                    grad_outputs = [
                        torch.ones_like(
                            energies,
                        )
                    ]
                    grad = torch.autograd.grad(
                        outputs=[
                            energies,
                        ],
                        inputs=[input["atom_pos"]],
                        grad_outputs=grad_outputs,
                        create_graph=self.model.training,
                    )

                    # Dump out gradient for forces
                    force_grad = grad[0]
                    if force_grad is not None:
                        forces = torch.neg(force_grad)
                        output["forces"] = forces

                # Take derivatives up to second order
                # if both forces and stresses are required
                if include_forces is True and include_stresses is True:
                    grad_outputs = [
                        torch.ones_like(
                            energies,
                        )
                    ]
                    grad = torch.autograd.grad(
                        outputs=[
                            energies,
                        ],
                        inputs=[input["atom_pos"], strain],
                        grad_outputs=grad_outputs,
                        create_graph=self.model.training,
                    )

                    # Dump out gradient for forces and stresses
                    force_grad = grad[0]
                    stress_grad = grad[1]

                    if force_grad is not None:
                        forces = torch.neg(force_grad)
                        output["forces"] = forces

                    if stress_grad is not None:
                        stresses = 1 / volume[:, None, None] * stress_grad / GPa
                        output["stresses"] = stresses
            finally:
                # Reset requires_grad to avoid side effects across calls
                original_atom_pos.requires_grad_(original_pos_requires_grad)
        return output

