"""CPU checkpoint inference for periodic CANVAS structures.

Return total energy (eV), Cartesian forces (eV/Å) and symmetric tensile
stress (eV/Å³). Optional backend imports stay local to each implementation.
"""

import warnings

import numpy as np

# Match the CODATA 2014 conversion of the original checkpoint adapters.
GPA_TO_EV_A3 = 1.0 / 160.21766208


def _tensor(voigt):
    """Expand xx, yy, zz, yz, xz, xy components without strain factors."""
    return np.asarray(voigt).reshape(6)[[[0, 5, 4], [5, 1, 3], [4, 3, 2]]]


class DeepMD:
    """Evaluate a single DeePMD frame in the checkpoint's species order."""

    def __init__(self, path, head):
        from deepmd.infer import DeepPot

        if path.endswith(".pth"):
            from deepmd.pt.utils.env import DEVICE

            if DEVICE.type != "cpu":
                raise ValueError("Set DEVICE=cpu before loading DeepMD PyTorch models")
        self.dp = DeepPot(path, head=head)
        self.type_dict = {el: i for i, el in enumerate(self.dp.get_type_map())}
        self.elements = set(self.type_dict)
        self.cutoff = self.dp.get_rcut()

    def evaluate_batch(self, cells, stress):
        """DeepPot shares a species ordering across all frames in a batch."""
        if any(list(c.elements) != list(cells[0].elements) for c in cells):
            return [self.evaluate(c) for c in cells]
        energies, forces, virials = self.dp.eval(
            coords=np.stack([c.cartesian_coords.ravel() for c in cells]),
            cells=np.stack([c.lattice.ravel() for c in cells]),
            atom_types=[self.type_dict[el] for el in cells[0].elements],
        )[:3]
        return [
            (e.item(), f, -0.5 * (w + w.T) / cell.volume if stress else None)
            for cell, e, f, w in zip(cells, energies, forces, virials.reshape(-1, 3, 3))
        ]

    def evaluate(self, cell):
        """Convert the compressive virial W to stress −(W + Wᵀ)/(2V)."""
        energy, forces, virial = self.dp.eval(
            coords=cell.cartesian_coords.reshape(1, -1),
            cells=cell.lattice.reshape(1, -1),
            atom_types=[self.type_dict[el] for el in cell.elements],
        )[:3]
        virial = virial[0].reshape(3, 3)
        return energy[0, 0], forces[0], -0.5 * (virial + virial.T) / cell.volume


class CHGNet:
    """Convert a CANVAS structure to the native CHGNet crystal graph."""

    def __init__(self, path, head):
        from canvas.potentials.mlip.networks.chgnet.model.model import CHGNet as Network

        self.model = Network.from_file(path).to("cpu").eval()

    def graph(self, cell):
        """Keep full Cartesian precision in the upstream graph converter."""
        from pymatgen.core import Structure

        crystal = Structure(
            cell.lattice,
            cell.elements,
            cell.cartesian_coords,
            coords_are_cartesian=True,
        )
        converter = self.model.graph_converter
        converter.tensor_dtype = next(self.model.parameters()).dtype
        return converter(crystal)

    def evaluate_batch(self, cells, stress):
        """Predict a list of variable-size crystal graphs in a single call."""
        predictions = self.model.predict_graph(
            [self.graph(cell) for cell in cells],
            task="efs" if stress else "ef",
            batch_size=len(cells),
        )
        if isinstance(predictions, dict):
            predictions = [predictions]
        result = []
        for cell, pred in zip(cells, predictions):
            energy = pred["e"] * (len(cell) if self.model.is_intensive else 1)
            sigma = None
            if stress:
                raw = pred["s"] * GPA_TO_EV_A3
                sigma = (raw + raw.T) / 2
            result.append((energy, pred["f"], sigma))
        return result

    def evaluate(self, cell):
        """Restore total energy for intensive checkpoints and convert GPa."""
        prediction = self.model.predict_graph(
            self.graph(cell), task="efsm", return_crystal_feas=True
        )
        energy = prediction["e"] * (len(cell) if self.model.is_intensive else 1)
        stress = prediction["s"] * GPA_TO_EV_A3
        return energy, prediction["f"], (stress + stress.T) / 2


class SevenNet:
    """Use SevenNet's own periodic edge builder and modality selection."""

    def __init__(self, path, head):
        import canvas.potentials.mlip.networks.sevenn._keys as keys
        from canvas.potentials.mlip.networks.sevenn.util import load_checkpoint

        from canvas.core.structure import Structure

        checkpoint = load_checkpoint(path)
        self.model = checkpoint.build_model().to("cpu").eval()
        self.model.set_is_batch_data(False)
        config = checkpoint.config
        self.cutoff = config[keys.CUTOFF]
        self.elements = {
            el for el, z in Structure.ELEMENT_TO_Z.items() if z in config[keys.TYPE_MAP]
        }
        modalities = self.model.modal_map
        if modalities and head not in modalities:
            raise ValueError(f"Select dataset_type from {list(modalities)}")
        if head and not modalities:
            warnings.warn("SevenNet checkpoint ignores dataset_type", stacklevel=2)
        self.head = head if modalities else None

    def graph(self, cell):
        """Construct a fresh graph for inference or differentiation."""
        import torch

        import canvas.potentials.mlip.networks.sevenn._keys as keys
        from canvas.potentials.mlip.networks.sevenn.atom_graph_data import AtomGraphData
        from canvas.core.neighborlist import directed_neighbors

        dtype = next(self.model.parameters()).dtype
        positions = cell.cartesian_coords
        src, dst, _, vectors = directed_neighbors(cell, self.cutoff)
        order = np.argsort(src, kind="stable")
        src, dst, vectors = src[order], dst[order], vectors[order]
        numbers = np.asarray(cell.atomic_numbers)
        graph = AtomGraphData.from_numpy_dict(
            {
                keys.NODE_FEATURE: numbers,
                keys.ATOMIC_NUMBERS: numbers,
                keys.POS: positions,
                keys.EDGE_IDX: np.array([src, dst]),
                keys.EDGE_VEC: vectors,
                keys.CELL_VOLUME: np.array(cell.volume),
                keys.NUM_ATOMS: np.array(len(cell)),
                keys.INFO: {},
            }
        )
        if dtype != torch.float32:
            graph[keys.POS] = torch.as_tensor(positions, dtype=dtype)
            graph[keys.EDGE_VEC] = torch.as_tensor(vectors, dtype=dtype)
            graph[keys.CELL_VOLUME] = torch.tensor(cell.volume, dtype=dtype)
        if self.head:
            graph[keys.DATA_MODALITY] = self.head
        return graph

    def evaluate(self, cell):
        """Reorder compressive xx, yy, zz, xy, yz, zx into tensile stress."""
        import canvas.potentials.mlip.networks.sevenn._keys as keys

        graph = self.graph(cell)
        result = self.model(graph)
        stress = -result[keys.PRED_STRESS].detach().numpy()
        return (
            result[keys.PRED_TOTAL_ENERGY].item(),
            result[keys.PRED_FORCE].detach().numpy()[: len(cell)],
            _tensor(stress[[0, 1, 2, 4, 5, 3]]),
        )


class MatterSim:
    """Build an M3GNet tensor graph directly from a periodic cell."""

    def __init__(self, path, head):
        from canvas.potentials.mlip.networks.mattersim.forcefield.potential import Potential

        self.model = Potential.from_checkpoint(load_path=path, device="cpu")
        self.args = self.model.model.model_args

    def graph(self, cell):
        """Construct a fresh graph for inference or differentiation."""
        import torch
        from pymatgen.optimization.neighbors import find_points_in_spheres

        # Preserve the CPU converter's pair order for float32 reductions.
        lattice = np.ascontiguousarray(cell.lattice, dtype=float)
        scaled = np.linalg.solve(lattice.T, cell.cartesian_coords.T).T
        positions = (scaled % 1.0 % 1.0) @ lattice
        tolerance = 1e-8
        src, dst, shifts, distances = find_points_in_spheres(
            positions,
            positions,
            r=self.args["cutoff"],
            pbc=np.asarray(cell.pbc, dtype=np.int64),
            lattice=lattice,
            tol=tolerance,
        )
        keep = (src != dst) | (distances > tolerance)
        edges = np.array([src[keep], dst[keep]], dtype=np.int64)
        eligible = np.flatnonzero(distances[keep] <= self.args["threebody_cutoff"])
        counts = np.zeros(edges.shape[1], dtype=np.int64)
        pairs = []
        for center in np.unique(edges[0, eligible]):
            bonds = eligible[edges[0, eligible] == center]
            counts[bonds] = len(bonds) - 1
            pairs.extend((i, j) for i in bonds for j in bonds if i != j)
        triples = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
        dtype = next(self.model.parameters()).dtype
        graph = {
            "atom_pos": torch.tensor(positions, dtype=dtype),
            "cell": torch.tensor(lattice[None], dtype=dtype),
            "pbc_offsets": torch.tensor(shifts[keep], dtype=dtype),
            "atom_attr": torch.tensor(cell.atomic_numbers, dtype=dtype)[
                :, None
            ],
            "edge_index": torch.from_numpy(edges),
            "three_body_indices": torch.tensor(triples, dtype=torch.long),
            "num_three_body": torch.tensor([len(triples)]),
            "num_bonds": torch.tensor([edges.shape[1]]),
            "num_triple_ij": torch.tensor(counts, dtype=torch.long)[:, None],
            "num_atoms": torch.tensor([len(cell)]),
            "num_graphs": torch.tensor(1),
            "batch": torch.zeros(len(cell), dtype=torch.long),
        }
        return graph

    def evaluate(self, cell):
        """Evaluate two- and three-body edges using the model's own cutoffs."""
        graph = self.graph(cell)
        result = self.model.forward(graph, include_forces=True, include_stresses=True)
        stress = result["stresses"].detach().numpy()[0]
        return (
            result["total_energy"].item(),
            result["forces"].detach().numpy(),
            (stress.astype(float) + stress.T.astype(float)) / 2 * GPA_TO_EV_A3,
        )


class OrbV2:
    """Construct a periodic ORB v2 graph for the direct prediction heads."""

    def __init__(self, model):
        self.model = model.to("cpu")

    def graph(self, cell):
        """Construct a fresh graph for inference or differentiation."""
        import torch
        from canvas.potentials.mlip.networks.orb_models.forcefield import featurization_utilities as features
        from canvas.potentials.mlip.networks.orb_models.forcefield.base import AtomGraphs

        dtype = next(self.model.parameters()).dtype
        config = self.model.system_config
        numbers = torch.tensor(cell.atomic_numbers, dtype=torch.long)
        lattice = torch.as_tensor(cell.lattice, dtype=torch.float64)
        pbc = torch.tensor(list(cell.pbc), dtype=torch.bool)
        positions = features.map_to_pbc_cell(
            torch.as_tensor(cell.cartesian_coords, dtype=torch.float64), lattice
        )
        edges, vectors, shifts = features.compute_pbc_radius_graph(
            positions=positions,
            cell=lattice,
            pbc=pbc,
            radius=config.radius,
            max_number_neighbors=config.max_num_neighbors,
            edge_method="knn_scipy",
            half_supercell=None,
            float_dtype=dtype,
            device="cpu",
        )
        lengths = torch.linalg.norm(lattice, dim=1)
        axes = lattice / lengths[:, None]
        cosine = (axes.roll(1, 0) * axes.roll(-1, 0)).sum(1)
        angles = torch.rad2deg(torch.acos(cosine.clamp(-1, 1)))
        graph = AtomGraphs(
            senders=edges[0],
            receivers=edges[1],
            n_node=torch.tensor([len(cell)]),
            n_edge=torch.tensor([len(edges[0])]),
            node_features={
                "atomic_numbers": numbers,
                "positions": positions,
                "atomic_numbers_embedding": torch.nn.functional.one_hot(
                    numbers, num_classes=118
                ).to(dtype=dtype),
                "atom_identity": torch.arange(len(cell)),
            },
            edge_features={"vectors": vectors, "unit_shifts": shifts},
            system_features={
                "cell": lattice[None],
                "pbc": pbc[None],
                "lattice": torch.cat((lengths, angles))[None],
            },
            node_targets={},
            edge_targets={},
            system_targets={},
            fix_atoms=None,
            tags=torch.zeros(len(cell)),
            radius=config.radius,
            max_num_neighbors=torch.tensor([config.max_num_neighbors]),
            system_id=None,
        ).to(device="cpu", dtype=dtype)
        return graph

    def evaluate(self, cell):
        """Use ORB's wrapped positions and original SciPy neighbor ordering."""
        graph = self.graph(cell)
        output = self.model.predict(graph)
        return (
            output["energy"].item(),
            output["forces"].detach().numpy(),
            _tensor(output["stress"].detach().numpy()),
        )
