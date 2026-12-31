"""Fixed-cell trajectory profiles and VASP thermodynamic log diagnostics."""

from pathlib import Path
import re

import numpy as np

from canvas.core.structure import ATOMIC_MASS_MAP


def trajectory_quality(filename, timestep_fs=None, block_frames=None, volumes_a3=None, frame_ids=None):
    """Read OSZICAR T/E/F or legacy OUTCAR ionic TOTEN and temperature.

    Report raw samples and OLS drift per ps. Block spread is the sample
    standard deviation of complete, non-overlapping block means.
    """
    path = Path(filename)
    samples = []
    outcar_energy, instantaneous, average = [], [], []
    is_oszicar = False
    spacing = timestep_fs
    for line in path.read_text(encoding="utf-8").splitlines():
        ionic = re.match(r"^\s*(\d+)\s+T=\s*(\S+).*?\bE=\s*(\S+).*?\bF=\s*(\S+)", line)
        if ionic:
            is_oszicar = True
            step, temperature, energy, free = ionic.groups()
            samples.append((int(step), float(temperature), float(energy), float(free)))
        elif not is_oszicar:
            potim = re.search(r"\bPOTIM\s*=\s*(\S+)", line)
            if spacing is None and potim:
                spacing = float(potim[1])
            # VASP uses distinct spacing in the ionic summary and SCF blocks.
            energy = re.search(r"free  energy   TOTEN\s*=\s*(\S+)", line)
            if energy:
                outcar_energy.append(float(energy[1]))
            temp = re.search(r"\btemperature\s+([+-]?\d+(?:\.\d+)?)\s*K", line, re.I)
            if temp and "EKIN_LAT" in line:
                instantaneous.append(float(temp[1]))
            if "mean temperature" in line and len(line)>=43:
                average.append(float(line[32:43]))
    if not is_oszicar:
        temperatures = instantaneous or average
        if len(temperatures) != len(outcar_energy):
            raise ValueError("OUTCAR ionic energy and temperature record counts differ.")
        samples = [(i,t,e,e) for i,(t,e) in enumerate(zip(temperatures,outcar_energy),1)]
    if frame_ids is not None:
        lookup = {int(row[0]):row for row in samples}
        indices = np.asarray(frame_ids,int)
        if len(indices)<2 or not set(indices).issubset(lookup):
            raise ValueError("Trajectory frame IDs do not match the log.")
        samples = [lookup[i] for i in indices]
        spacing /= np.diff(indices)[0]
    if len(samples) < 2 or spacing is None or not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("Need at least two ionic log records and positive saved-step spacing.")
    steps, temperature, energy, free = np.asarray(samples).T
    if not np.isfinite(samples).all() or np.any(np.diff(steps) <= 0):
        raise ValueError("Ionic records must be finite and strictly ordered.")
    elapsed = (steps-steps[0])*spacing
    data = {"temperature_k": temperature, "free_energy_ev": free}
    if is_oszicar:
        data["md_energy_ev"] = energy
    if volumes_a3 is not None:
        volumes = np.asarray(volumes_a3, float)
        if volumes.shape != steps.shape or not np.isfinite(volumes).all() or np.any(volumes <= 0):
            raise ValueError("Volume samples must match the ionic log one to one.")
        if not np.allclose(volumes, volumes[0], rtol=1e-10, atol=1e-10):
            data["volume_a3"] = volumes
    return dict(ionic_steps=steps.astype(int),
                audit=dict(source_format="OSZICAR" if is_oszicar else "OUTCAR",
                           statistics_only=True, time_unit="fs",
                           energy_unit="eV", temperature_unit="K",
                           losses=["coordinates", "atom_ids"],
                           intervals_fs=np.diff(elapsed).tolist()),
                **quality_statistics(elapsed,data,block_frames))


def quality_statistics(elapsed, data, block_frames):
    """Mean, linear drift per ps and sample SD of complete block means."""
    elapsed = np.asarray(elapsed,float)
    if elapsed.ndim!=1 or not len(elapsed) or not np.isfinite(elapsed).all() or np.any(np.diff(elapsed)<=0):
        raise ValueError("Quality statistics require an increasing, finite time axis.")
    block = max(1,len(elapsed)//5) if block_frames is None else block_frames
    if not isinstance(block, int) or not 1 <= block <= len(elapsed):
        raise ValueError("Block length must be a positive number of sampled frames.")
    nblocks = len(elapsed)//block
    stats = {}
    t = elapsed/1000
    for name, values in data.items():
        means = values[:nblocks*block].reshape(nblocks,block).mean(axis=1)
        drift = np.polyfit(t,values-values[0],1)[0] if len(t)>1 else None
        stats[name] = dict(mean=values.mean(), drift_per_ps=drift,
                           block_sd=means.std(ddof=1) if nblocks>1 else None,
                           block_means=means)
    return dict(time_fs=elapsed, block_frames=block,
                complete_blocks=nblocks, excluded_tail=len(elapsed)%block,
                samples=data, statistics=stats)


def local_fluctuations(coords, alignment):
    """Selected-atom RMSD to first frame and RMSF about each fitted mean (Å)."""
    if alignment not in ("none","translation","rotation"):
        raise ValueError("alignment must be none, translation or rotation")
    fitted = coords.copy()
    reference = fitted[0].copy()
    if alignment != "none":
        fitted -= fitted.mean(axis=1,keepdims=True)
        center = reference.mean(axis=0)
        if alignment == "rotation":
            for frame in fitted:
                left, _, right = np.linalg.svd(frame.T @ (reference-center))
                left[:,-1] *= np.linalg.det(left @ right)
                frame[:] = frame @ left @ right
        fitted += center
    rmsd = np.sqrt(np.mean(np.sum((fitted-reference)**2,axis=2),axis=1))
    rmsf = np.sqrt(np.mean(np.sum((fitted-fitted.mean(axis=0))**2,axis=2),axis=0))
    return rmsd,rmsf


def voxel_distribution(coords, cells, grid_spacing, pbc):
    """Count primary-cell positions in fractional voxels, normalized to probability."""
    if not np.isfinite(grid_spacing) or grid_spacing <= 0 or not all(pbc):
        raise ValueError("SDF needs a positive spacing and three periodic directions.")
    cell = cells[0]
    intervals = np.minimum(np.linalg.norm(cell,axis=1)/grid_spacing,200).astype(int)
    shape = np.clip(intervals+intervals%2,10,200)
    fractional = (coords @ np.linalg.inv(cells)) % 1
    indices = np.minimum((fractional.reshape(-1,3)*shape).astype(int),shape-1)
    counts = np.bincount(np.ravel_multi_index(indices.T,shape),minlength=np.prod(shape))
    return {"cell_a": cell, "grid_shape": shape,
            "probability": counts.reshape(shape)/len(indices)}


def layer_profile(coords, cell, elements, axis, bins, block_frames):
    """Pool slab occupations per species; compute complete-block density SD."""
    lengths = np.linalg.norm(cell,axis=1)
    if axis not in ("a","b","c") or bins < 1 or not 1 <= block_frames <= len(coords):
        raise ValueError("Invalid layer axis, bins or block length.")
    if not np.allclose(cell @ cell.T,np.diag(lengths**2),rtol=1e-10,atol=1e-10):
        raise ValueError("Layer profiles require an orthogonal cell.")
    axis_id = "abc".index(axis)
    fractional = (coords @ np.linalg.inv(cell))[:,:,axis_id] % 1
    positions = np.minimum((fractional*bins).astype(int),bins-1)
    volume = abs(np.linalg.det(cell))/bins
    groups = {}
    nblocks = len(coords)//block_frames
    mass = np.array([ATOMIC_MASS_MAP[symbol] for symbol in elements])
    total = np.array([np.bincount(row,minlength=bins) for row in positions]).sum(axis=0)
    labels = np.asarray(elements)
    for symbol in [None,*dict.fromkeys(elements)]:
        mask = np.ones(len(elements),bool) if symbol is None else labels == symbol
        count = np.array([np.bincount(row[mask],minlength=bins) for row in positions])
        weighted = np.bincount(positions[:,mask].ravel(),
                               weights=np.tile(mass[mask],len(coords)),minlength=bins)
        blocks = count[:nblocks*block_frames].reshape(nblocks,block_frames,bins).mean(axis=1)/volume
        pooled = count.sum(axis=0)
        groups[symbol or "total"] = dict(
            number_density_a3=pooled/(len(coords)*volume),
            mass_density_g_cm3=weighted*1.66053906660/(len(coords)*volume),
            atomic_fraction=np.divide(pooled,total,out=np.zeros(bins),where=total>0),
            number_density_block_sd=blocks.std(axis=0,ddof=1) if nblocks>1 else None)
    return dict(distance_a=(np.arange(bins)+.5)*lengths[axis_id]/bins, groups=groups,
                bin_volume_a3=volume, complete_blocks=nblocks)



def local_temperature(coords, velocities, elements, cell, mobile, axis, bins, pbc):
    """Subtract projected mass-weighted bin flow before computing kinetic T."""
    from types import SimpleNamespace

    from canvas.constants import AMU_TO_EV_FS2_PER_ANG2, BOLTZMANN_CONSTANT_EV_K
    from .constraints import FixedCellMotion

    if axis not in ("a", "b", "c") or type(bins) is not int or bins < 1:
        raise ValueError("Expected a lattice axis a/b/c and positive integer bins.")
    if velocities is None:
        raise ValueError("Local temperature requires saved velocities.")
    k = "abc".index(axis)
    fraction = (coords @ np.linalg.inv(cell))[:, :, k]
    if pbc[k]:
        fraction %= 1
    elif np.any((fraction < 0) | (fraction > 1)):
        raise ValueError("Nonperiodic positions must be inside the bin domain.")
    labels = np.minimum((fraction*bins).astype(int), bins-1)
    masses = np.asarray([ATOMIC_MASS_MAP[e] for e in elements], float)
    dof = np.zeros((len(coords), bins), int)
    thermal = np.zeros_like(dof, float)
    flow = np.full((*dof.shape, 3), np.nan)
    for frame, ids in enumerate(labels):
        for b in np.unique(ids):
            keep = ids == b
            motion = FixedCellMotion(SimpleNamespace(
                cartesian_coords=coords[frame, keep], masses=masses[keep],
                selective_mask=mobile[keep], lattice=cell))
            dof[frame, b] = motion.degrees(True)
            if motion.rank:
                v = np.asarray(velocities)[frame, keep]
                flow[frame, b] = motion.inverse @ (motion.masses @ motion.project(v))
                relative = motion.velocities(v, True)
                thermal[frame, b] = (motion.masses @ np.sum(relative**2, axis=1)
                                     * AMU_TO_EV_FS2_PER_ANG2 / BOLTZMANN_CONSTANT_EV_K)
    total = dof.sum(axis=0)
    temp = np.divide(thermal.sum(axis=0), total, where=total > 0,
                     out=np.full(bins, np.nan))
    return dict(fractional_centers=(np.arange(bins)+.5)/bins, axis=axis,
                flow_m_s=flow*1e5, degrees_of_freedom=dof, temperature_k=temp,
                insufficient_frames=(dof == 0).sum(axis=0),
                usable_frames=(dof > 0).sum(axis=0))
