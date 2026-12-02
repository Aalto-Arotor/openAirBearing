# Miettinen 2024, Annular thrust, annular seals

Two annular graphite seals of the same size and different permeability,
with a pressurised chamber at the bore. Load, stiffness, the three mass
flows and the pressure profile are compared in the nondimensional form of
the reference, for a seal fed over its whole back and for one fed through
its three supply grooves:

$$
W = \frac{w}{A p_a}, \quad
K = \frac{k h}{A p_a}, \quad
\dot{M} = \frac{\dot{m} \mu h_p}{A \rho \kappa p_a}, \quad
P = \frac{p}{p_a}, \quad
R = \frac{r}{r_a}, \quad
\beta = \frac{6 \kappa r_a^2}{h_p h^3}, \quad
A = \pi (r_a^2 - r_c^2)
$$

## Mesh

The uniform feed is a closed form along the radius. The groove-fed seal is
meshed in circles with nodes on the groove edges, at the ring spacing of
the Vainio 2023 case, where halving and doubling it moved load, flow and
stiffness by far less than any deviation.
