# 08 — Light-induced carriers: equations, sources and numerical method

Light inside a silicon ring creates free carriers. They shift the resonance blue, add loss, flow out of the reverse-biased junction as photocurrent, and heat the ring. This note gives the equations the model uses, the papers behind them, how they are solved, and how large the effects are in the Lightmatter 2026 ring. The feature is off by default. Turn it on with `fidelity.nonlinear_optics: carriers`.

## What the numbers say

One quiet Lightmatter 2026 ring at its own lock point (Q about 3900), from the compiled plant. The bus power is the laser power minus the 6 dB chip input loss.

| Laser line | Bus power | Recombination lifetime | Carrier shift | Photocurrent | Added TPA and FCA loss |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 dBm | 1.58 mW | 1 ns | -0.57 pm | 1.08 µA | 0.05 dB/cm |
| 10 dBm (nominal) | 2.51 mW | 1 ns | -0.93 pm | 1.89 µA | 0.08 dB/cm |
| 11 dBm | 3.16 mW | 1 ns | -1.19 pm | 2.54 µA | 0.10 dB/cm |
| 10 dBm | 2.51 mW | 0.1 ns | -0.19 pm | 1.72 µA | 0.07 dB/cm |
| 10 dBm | 2.51 mW | 10 ns | -6.30 pm | 1.91 µA | 0.21 dB/cm |

Self-heating shifts the same ring by about 1130 pm at nominal power, so the carriers are a correction below 0.1 % at a 1 ns lifetime and about 0.6 % at 10 ns. The junction current times the bias adds 2.2 µW of heat, about 1.6 pm. The carriers matter most where they are not collected: near or below 0 V, or with a long lifetime in the undoped part of the ring.

## Equations

Symbols: $`P`$ circulating power, $`S`$ its sum over beams, $`A`$ effective area, $`N`$ carrier-pair density, $`f`$ share of the circumference covered by the junction, $`L`$ circumference, $`V`$ reverse bias.

**Pair generation.** Two-photon absorption (TPA) removes $`\beta P^2/A`$ watts per metre and makes one pair for two photons. Defect and surface states absorb single sub-bandgap photons and make one pair each.

```math
G = \frac{1}{h\nu A}\left(\frac{\beta M}{2A} + \alpha_\mathrm{pg} S\right), \qquad
\alpha_\mathrm{TPA} = \frac{\beta M}{A S}, \qquad
M = 2S^2 - \sum_b P_b^2
```

$`M`$ counts each beam's own absorption once and the absorption between two different beams twice, the standard result for non-degenerate two-photon absorption. For one beam $`M = P^2`$. $`\alpha_\mathrm{pg}`$ is part of the loss the ring already has, so it adds no loss.

**Carrier balance.** Under the junction, carriers recombine or are swept out by the field. In the rest of the ring they can only recombine.

```math
\frac{dN_j}{dt} = G - N_j\left(\frac{1}{\tau_\mathrm{rec}} + \frac{1}{\tau_\mathrm{sw}}\right), \qquad
\frac{dN_p}{dt} = G - \frac{N_p}{\tau_\mathrm{rec}}
```

```math
\frac{1}{\tau_\mathrm{sw}} = \frac{v_d}{d}, \qquad
v_d = \frac{\mu E}{1 + \mu E / v_\mathrm{sat}}, \qquad
E = \frac{\max(V + V_\mathrm{bi},\ 0)}{d}
```

The hole mobility and saturation velocity are used because holes leave last. With the nominal $`d = 0.4`$ µm this gives 11 ps at 1.05 V.

**Index and loss.** The 1.3 µm plasma-dispersion fit that already describes the doped junction gives both, weighted by the mode's sensitivity to the silicon index and by the share of the ring each density covers.

```math
\Delta n = -(p N^q + r N^s), \qquad \Delta\alpha = a N^b + c N^d, \qquad
\Delta\lambda_r = \frac{\lambda_r}{n_g}\,\overline{\Delta n_\mathrm{eff}}
```

**Photocurrent and heat.** Only swept carriers reach the contacts. Absorbed light already counts as heat at its full photon energy, and the supply adds $`I V`$.

```math
I = q f A L \frac{N_j}{\tau_\mathrm{sw}}, \qquad
P_\mathrm{heat} = \eta\alpha_i\text{-part} + (\alpha_\mathrm{TPA} + \alpha_\mathrm{FCA})\text{-part} + I V
```

Setting `ring.monitor.source: junction_photocurrent` feeds $`I`$ to the monitor chain in place of the drop photodiode current.

**Time-domain ring.** The plant assumes that light follows the carriers at once. `mrm/waveform/carrier_dynamics.py` drops that assumption for one ring and checks the plant's self-oscillation. It solves

```math
\frac{da}{dt} = -\left(i\Delta + \tfrac{\kappa}{2}\right)a - i\sqrt{\kappa_e P_\mathrm{in}}, \qquad
\frac{dT}{dt} = \frac{R_\mathrm{th}P_\mathrm{heat} - T}{\tau_\mathrm{th}}, \qquad
\Delta = \Delta_0 + \frac{2\pi c}{\lambda^2}\left(\Delta\lambda_r + s T\right)
```

with the two carrier equations above.

## Sources

| Used for | Paper |
| --- | --- |
| Coupled field, carrier and heat equations; self-pulsing in silicon microcavities | Johnson, Borselli, Painter, Opt. Express 14, 817 (2006) |
| Linear stability analysis and the oscillation threshold | Abrams et al., Phys. Rev. Lett. 112, 123901 (2014) |
| The same effects in reverse-biased ring modulators, lifetime near 0.1 ns | de Cea, Atabaki, Ram, Opt. Express 27, 24274 (2019) |
| Lifetime against reverse bias, 3 ns down to 12.2 ps | Turner-Foster et al., Opt. Express 18, 3582 (2010) |
| Two-photon coefficient near 1.3 µm | Lin et al., Appl. Phys. Lett. 91, 021111 (2007); Bristow et al., Appl. Phys. Lett. 90, 191104 (2007) |
| Generation rate and beam-pair factor | Lin, Painter, Agrawal, Opt. Express 15, 16604 (2007) |
| Carrier index and loss | Nedeljkovic, Soref, Mashanovich, IEEE Photonics J. 3, 1171 (2011) |
| Drift velocity | Jacoboni et al., Solid-State Electron. 20, 77 (1977) |
| Sub-bandgap photocurrent of doped rings, linear in power | Yu et al., Opt. Lett. 37, 4681 (2012) |

The pair-creating loss $`\alpha_\mathrm{pg}`$ is the least certain input. Yu et al. measured near 1550 nm and imply about 0.02 dB/cm. The preset uses 0.1 dB/cm, which gives about 0.75 mA per watt on the bus. A measured junction photocurrent of the real ring would replace it. The 0.4 µm sweep distance is an assumption, chosen from the core width and checked against the 12.2 ps measurement.

## Numerical method

- **In the plant tick** ([carriers.py](../../mrm/plant/optical/carriers.py)). Each tick advances both densities by the exact solution of the carrier balance at constant $`G`$ and rate $`r`$ (recombination plus sweep-out):

```math
N(t + h) = N(t)\,e^{-rh} + \frac{G}{r}\left(1 - e^{-rh}\right)
```

  At the default 1 µs tick and a 1 ns lifetime the exponential is zero and the carriers are settled in every tick. With a tick shorter than the lifetime the same line follows them in time. Their shift changes the light that makes them, so $`G`$ and $`\alpha_\mathrm{TPA}`$ are solved together by a damped secant iteration to a relative change of $`10^{-9}`$. A solve that runs out of passes is counted in the run diagnostics as `carriers_not_converged`. The start point is the last tick's state, so a ring stays on its branch. Powers are averaged over the two data levels because carriers and heat integrate over many bits. The ring input power is the one recorded in the previous tick, the same lag the plant uses between rings.
- **In the warm start.** The lock survey calls the same solver with an infinite interval, so a run starts at a code that already includes the carriers.
- **In the time domain** ([carrier_dynamics.py](../../mrm/waveform/carrier_dynamics.py)). Settled states come from a scan over stored energy, where the needed input power is an explicit function even in a bistable ring. The eigenvalues of the linearized equations name each state stable, a saddle or oscillating. A stiff solver (LSODA) integrates the motion.

## Self-oscillation

The nominal modulator does not oscillate at any scanned cold detuning (60 half linewidths), at 2.5 or 8 mW on the bus, with a lifetime up to 10 ns, or with the bias removed. Its photons leave too quickly for the carrier shift to compete with the linewidth. The same equations do pulse for a passive ring with a loaded Q of 30 000 and a 10 ns lifetime (period 0.17 µs at 1 mW) and with a Q of 100 000 and 1 ns (0.20 µs). Collecting the carriers at 1.05 V stops the first of these.

The main simulator shows the same pulsing once `sim.dt_plant_s` is short enough, down to 10 ps. The test ring has a Q of 30 000, a 10 ns lifetime, one 1 µs thermal pole and 1 mW on the bus. The time-domain model gives a period of 0.404 µs and a temperature swing of 0.672 K.

| Plant tick | Period | Temperature swing |
| ---: | ---: | ---: |
| 1 µs | no pulsing | - |
| 10 ns | 0.345 µs | 0.627 K |
| 1 ns | 0.397 µs | 0.664 K |
| 0.2 ns | 0.401 µs | 0.669 K |

So use a tick of about a tenth of the carrier lifetime or less. The default 1 µs tick cannot show the pulsing: the ring drops to its cold state instead. The nominal modulator followed at 1 ns for 10 µs stays at its lock.

## Limits

- Pulsing needs a tick well below the carrier lifetime. A run at the default 1 µs tick gives no warning that a high-Q ring would pulse. Check such a ring with `carrier_dynamics.py` or a fine tick.
- Light follows the carriers at once in the plant. This holds while photons leave much faster than carriers do. At a Q of 30 000 that is 21 ps against 10 ns.
- Both data levels see the same carrier density.
- Kerr shift, avalanche gain, carrier diffusion and the voltage drop of the photocurrent across the series resistance are left out. The Kerr shift is below 2 pm at 9 dBm on the bus (`test_nonlinear_bounds`).
- The oracle's detuning scan holds the carriers at their value for the present detuning.
- Controllers that carry their own ring model do not include the carriers.
- An eight-ring tick takes about 1.8 times as long with carriers on (31 against 17 µs per bank). It is unchanged with them off.
- The time-domain model keeps one laser line, one direction, a constant voltage and one thermal pole.
