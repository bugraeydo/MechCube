# Representative finite-element validation

The first-paper V4 validation used Abaqus/Standard 2024, two-dimensional plane stress, CPS8R elements, an unnamed homogeneous isotropic material (`E = 210000 MPa`, `nu = 0.27`), 2 and 4 mm crack-tip partitions, collapsed single-node quarter-point tips, four interaction-integral contours, crack-aligned Q-vectors, coordinate-resolved equal outward tractions, and minimal rigid-body suppression.

The predeclared campaign contains six geometry strata, three low/central/high physical cases per stratum, and three meshes with nominal global seeds 3.00, 2.00, and 1.34 mm: 54 principal analyses. A separate three-mesh rerun covers the historical Holes_HC worst case.

All 54 principal analyses completed. Contour-1 reference-to-fine relative differences have median 0.027%, P90 0.065%, and maximum 0.078%. The verdict is **conditionally supported** because one Holes_HC central case has localized contour-4 reference-mesh sensitivity; contours 1-3 and the fine-mesh plateau remain stable.

This is representative evidence. It does not establish that all 122,339 historical records are mesh- or contour-converged.

See `fe_validation/README.md` for execution commands and `fe_validation/results/` for machine-readable summaries.

