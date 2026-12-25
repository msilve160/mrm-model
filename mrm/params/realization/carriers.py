# Pack the light-induced carrier parameters of each ring.
from __future__ import annotations

import numpy as np

from mrm.materials import physics_arora_mobility
from mrm.material_properties.carriers import helper_carrier_coefficients
from mrm.params.config import Config
from mrm.params.realization.properties import (
    CarrierParams,
    JunctionParams,
    MonitorParams,
    OpticsParams,
    RealizeError,
)
from mrm.params.realization.world_inputs import WorldInputs

# holes drift more slowly than electrons and so set how fast the junction empties.
# their mobility is taken at the 1e18 cm^-3 doping behind ring.junction.loss_ratio_q and at 300 K.
SWEEP_MOBILITY_DOPING_PER_CM3 = 1e18
SWEEP_MOBILITY_TEMPERATURE_K = 300.0
# saturated drift velocity of holes in silicon near 300 K, m/s (Jacoboni et al., Solid-State Electron. 20, 77 (1977)).
HOLE_SATURATION_VELOCITY_M_PER_S = 8.0e4


# build the packed carrier rows, or return None when the device leaves light-induced carriers out.
# the parameters are independent inputs, except that the pair-creating absorption must fit inside the ring's heat-producing loss.
def _assembly_carriers(
    cfg: Config,  # cfg = device (mixed units) - resolved hardware settings in their declared units - type Config
    inputs: WorldInputs,  # inputs = inputs (SI units) - solved quantities and record of assumed defaults - type WorldInputs
    optics: OpticsParams,  # optics = optics (SI units) - realized ring loss used to bound the pair-creating absorption - type OpticsParams
    junction: JunctionParams,  # junction = junction (SI units) - built-in voltage and covered fraction of each ring - type JunctionParams
    monitor: MonitorParams,  # monitor = monitor (SI units) - acquisition chain and the current it reads - type MonitorParams
    BN: tuple[int, int],  # BN = dimensions (1) - world count followed by ring count - type tuple[int, int]
) -> (
    CarrierParams | None  # return = carriers (SI units) - carrier parameters of every ring, or None when switched off - type CarrierParams | None
):
    # the plant package reads realized parameters, so load its column names only when a device is assembled.
    from mrm.plant.optical import carriers as columns

    # the default device keeps the power bound and carries no light-induced state.
    if cfg.helper_device_value("fidelity.nonlinear_optics", "off") == "off":
        # a photocurrent monitor would read zero for ever without the carriers that supply it.
        if monitor.source == 1:
            raise RealizeError("ring.monitor.source junction_photocurrent needs fidelity.nonlinear_optics = carriers")
        # no record means that every later step skips the carriers.
        return None
    # read the independent inputs in SI units, one value per world and ring.
    beta = inputs.packing_field("ring.carriers.two_photon_absorption_m_per_w", BN)
    area = inputs.packing_field("ring.carriers.mode_area_um2", BN)
    weight = inputs.packing_field("ring.carriers.index_weight_silicon", BN)
    lifetime = inputs.packing_field("ring.carriers.recombination_lifetime_ns", BN)
    distance = inputs.packing_field("ring.carriers.sweep_distance_um", BN)
    generation_loss = inputs.packing_field("ring.carriers.photogeneration_loss_db_per_cm", BN)
    # a sweep or fabrication draw can reach a zero area, lifetime or distance, and each one divides the carrier balance.
    for name, value in (("mode_area_um2", area), ("recombination_lifetime_ns", lifetime), ("sweep_distance_um", distance)):
        # the comparison also rejects a value that is not a number.
        if not np.all(value > 0):
            raise RealizeError(f"ring.carriers.{name} must be positive in every simulated world")
    # carriers come out of absorption the ring already has, so they cannot use more of it than exists.
    if np.any(generation_loss > optics.alpha_heat_per_m):
        raise RealizeError("ring.carriers.photogeneration_loss_db_per_cm exceeds the ring's heat-producing loss")
    packed = np.zeros((*BN, columns.CARRIER_COLUMN_COUNT))
    packed[..., columns.CARRIER_COLUMN_TWO_PHOTON_COEFFICIENT] = beta
    packed[..., columns.CARRIER_COLUMN_MODE_AREA] = area
    packed[..., columns.CARRIER_COLUMN_SILICON_INDEX_WEIGHT] = weight
    # a lifetime enters the carrier balance as its reciprocal, a rate in 1/s.
    packed[..., columns.CARRIER_COLUMN_RECOMBINATION_RATE] = 1.0 / lifetime
    packed[..., columns.CARRIER_COLUMN_SWEEP_DISTANCE] = distance
    # the mobility fit is in cm^2/(V s), and 1 m^2 is 1e4 cm^2.
    packed[..., columns.CARRIER_COLUMN_LOW_FIELD_MOBILITY] = 1e-4 * float(
        physics_arora_mobility(SWEEP_MOBILITY_DOPING_PER_CM3, SWEEP_MOBILITY_TEMPERATURE_K, "p"))
    packed[..., columns.CARRIER_COLUMN_SATURATION_VELOCITY] = HOLE_SATURATION_VELOCITY_M_PER_S
    packed[..., columns.CARRIER_COLUMN_LINEAR_GENERATION_LOSS] = generation_loss
    packed[..., columns.CARRIER_COLUMN_BUILT_IN_VOLTAGE] = junction.v_bi_v
    packed[..., columns.CARRIER_COLUMN_JUNCTION_FILL_FRACTION] = junction.fill_fraction
    # the same 1.3 um plasma-dispersion fit describes the doped junction elsewhere in the model.
    packed[..., columns.CARRIER_COLUMN_FIT_START:] = helper_carrier_coefficients("nsm2011", 1.3)
    return CarrierParams(
        two_photon_absorption_m_per_w=beta, mode_area_m2=area, index_weight_silicon=weight,
        recombination_lifetime_s=lifetime, sweep_distance_m=distance, photogeneration_loss_per_m=generation_loss,
        packed=packed)
