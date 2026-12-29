# 09 — Electrical crosstalk between rings

The rings of a bank share a ground and sit next to each other, so the voltage on one junction depends on the other rings' heaters and data. The model has two terms for this. Both are zero by default because no value is published for the Lightmatter chip.

| Key | Meaning | Default | Range |
| --- | --- | ---: | ---: |
| `array.heater_ground_resistance_ohm` | ground resistance $`R_g`$ that heaters and junctions share | 0 | 0 to 2 ohm |
| `array.neighbour_drive_coupling` | junction voltage per volt of an adjacent ring's drive, $`c`$ | 0 | 0 to 0.135 |

## Equations

**Shared ground.** Heater current returning through $`R_g`$ lifts the ground of every junction, which takes reverse bias from all rings alike. The current is the one solved in the previous tick.

```math
V_\mathrm{bias} \leftarrow V_\mathrm{bias} - R_g \sum_n I_{H,n}
```

**Neighbouring data.** The drive of ring $`m`$ reaches the junction of an adjacent ring as $`\pm c V_{\mathrm{pp},m}/2`$. The data of different rings are independent and average to zero, so the bias does not move. The model takes the worst case, where both neighbours push each level toward the middle of the eye:

```math
V_0 \leftarrow V_0 + \frac{c}{2}\sum_{m = n \pm 1} V_{\mathrm{pp},m}, \qquad
V_1 \leftarrow V_1 - \frac{c}{2}\sum_{m = n \pm 1} V_{\mathrm{pp},m}
```

A driver that is off couples nothing, and an eye can close but not invert. Switching heat still uses the full driven swing.

## Sources

| Used for | Paper |
| --- | --- |
| A shared ground path as the main cause of crosstalk between modulators on one chip | Yao, Gilardi, Smit, Wale, Integrated Photonics Research 2015, IM2B.3, [doi:10.1364/IPRSN.2015.IM2B.3](https://doi.org/10.1364/IPRSN.2015.IM2B.3) |
| Size of the coupling between neighbouring drives, and how it falls with distance | Jiang et al., J. Lightwave Technol. 36, 1713 (2018), [doi:10.1109/JLT.2018.2789582](https://doi.org/10.1109/JLT.2018.2789582) |
| Leakage from a doped heater into the junction (not modelled) | Murthy et al., Proc. SPIE 11987 (2022), [doi:10.1117/12.2607287](https://doi.org/10.1117/12.2607287) |

Jiang et al. report about -20 dB between Mach-Zehnder modulators 200 µm apart and -17.4 dB at worst, which are 0.10 and 0.135 as voltage ratios. Those are long parallel electrodes. Rings are far shorter but sit closer together, so the numbers only set the range here. $`R_g`$ is a guess.

## Size of the effect

Eight Lightmatter 2026 rings at 25 °C and 1.05 V, each at its own lock point. The heaters draw 132 mA together.

| Setting | Bias at each junction | Change in modulation amplitude |
| --- | ---: | ---: |
| $`R_g`$ = 1 ohm | -0.13 V | +0.14 dB |
| $`c`$ = 0.10 | unchanged | -0.95 dB (-0.45 dB for the two end rings) |
| $`c`$ = 0.135 | unchanged | -1.34 dB (-0.61 dB for the two end rings) |

Losing bias raises the amplitude slightly because the junction shifts more per volt at low bias. The heater power at lock moves by less than 0.03 mW in every case.

## Limits

- The coupling is one number, with no dependence on frequency or on the shape of the edges. It reaches adjacent rings only, by ring index.
- Because the closure is the worst case, the average amplitude in real traffic is better than the model says.
- The shared ground is one resistance for the whole bank. Rings nearer the ground pad would lose less bias.
- Leakage through the parasitic junction between a doped heater and the modulator contacts is left out. Murthy et al. see it turn on near 1 V.
- Controllers that carry their own ring model, and the replicas of published measurements, do not include the crosstalk.
