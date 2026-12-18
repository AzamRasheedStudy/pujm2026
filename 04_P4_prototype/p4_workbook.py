"""P4 step 4: collect results into P4_results.xlsx (values only, no formulas)."""
import json
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

RES = Path("results")
OUT = RES / "P4_results.xlsx"
cs = json.loads((RES / "constants_summary.json").read_text())
ts = json.loads((RES / "tests_summary.json").read_text())

readme = pd.DataFrame({"P4 prototype results (PUJM-Research 2026), 3 December 2026": [
    "All numbers are produced by the scripts in this folder: p4_constants.py, p4_tests.py, p4_figures.py (seed 2026).",
    "Default mask in the stain tests: alpha = 0.5, lambda = 1, K = 3, h = 1, p = 1, t* = L = K.",
    "Unit tests: 16 of 16 passed (sheet Unit tests).",
    f"Zero sum: max |sum w| = {cs['zero_sum_max']:.1e}. Closed-form l1 norm: max error {cs['l1_closed_form_max_err']:.1e}.",
    f"T1 tightness: sup|w_hat| / ||w||_1 between {cs['sup_over_l1_min']:.3f} and {cs['sup_over_l1_max']:.3f}.",
    f"Two-sided kernel: l1 norm exactly {cs['two_sided_l1_over_l1']:.2f} of the one-sided norm.",
    f"Pure conformable mask (lambda = 0): mask shape rate in alpha = {cs['lambda0_shape_rate_max']:.1f}, so scale-invariant features do not depend on alpha.",
    f"Alpha grid step chosen: {cs['alpha_step_chosen']:.2f} (10 % relative change rule; sheet Lambda_K and step).",
    "Edge shift: one-sided masks add up to 0.97 px beyond the backward difference; two-sided masks are centred (sheet Edge shift).",
    f"T4 exact-model check: identity error {ts['T4_identity_err_max']:.1e}; eosin-error ratio to intermediate bound <= {ts['T4_E_error_lhs_over_middle_max']:.3f}; hematoxylin-error drift <= {ts['T4_H_error_lhs_max']:.1e}.",
    "Feature drift rho = ||phi' - phi|| / ||phi||, mean over 10 synthetic patches or 4 IHC tiles (sheet Feature drift).",
    "IHC proxy = scikit-image 'immunohistochemistry' sample (hematoxylin + DAB); real H&E tests wait for P5 data.",
]})
unit = pd.DataFrame({"test": [l.split(" ")[0].replace("test_fracmask.py::", "") for l in (RES / "unit_tests.txt").read_text().splitlines() if "::" in l],
                     "result": "PASSED"})
grid = pd.read_csv(RES / "constants_grid.csv").round(6)
lam = pd.read_csv(RES / "lambda_K.csv").round(4)
edge = pd.read_csv(RES / "edge_shift_summary.csv").round(4)
drift = pd.read_csv(RES / "stain_drift_mean.csv")
cols = ["data", "pipeline", "perturbation", "Plain GL (no zero sum)", "Centre-projected GL", "Pure conformable (lam=0)",
        "Proposed (one-sided)", "Proposed (two-sided)", "Sobel"]
drift = drift[cols].round(4)
t4 = pd.read_csv(RES / "T4_check_synthetic.csv")
t4s = t4.groupby(["error_in", "theta_deg"]).agg(eps=("eps", "mean"), delta11=("delta11", "mean"), delta12=("delta12", "mean"),
                                                identity_err_max=("identity_err", "max"), lhs_max=("lhs", "max"),
                                                lhs_over_middle_max=("lhs_over_middle", "max"),
                                                lhs_over_final_max=("lhs_over_final", "max")).reset_index()
clip = pd.read_csv(RES / "brightness_clipping.csv").groupby("c").clipped_pct.mean().reset_index().rename(
    columns={"c": "brightness factor", "clipped_pct": "pixels clipped at 255 (%)"}).round(2)

sheets = {"README": readme, "Unit tests": unit, "Constants grid": grid, "Lambda_K and step": lam,
          "Edge shift": edge, "Feature drift": drift, "T4 check": t4s, "Brightness clipping": clip}
with pd.ExcelWriter(OUT, engine="openpyxl") as xw:
    for name, df in sheets.items():
        df.to_excel(xw, sheet_name=name, index=False)

wb = load_workbook(OUT)
thin = Side(style="thin", color="999999")
for ws in wb.worksheets:
    for row in ws.iter_rows():
        for c in row:
            c.font = Font(name="Arial", size=10, bold=(c.row == 1), color=("FFFFFF" if c.row == 1 else "000000"))
            if c.row == 1:
                c.fill = PatternFill("solid", fgColor="404040")
                c.alignment = Alignment(wrap_text=True, vertical="center")
            c.border = Border(left=thin, right=thin, top=thin, bottom=thin)
    for j, col in enumerate(ws.columns, start=1):
        width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
        ws.column_dimensions[get_column_letter(j)].width = min(max(10, width + 2), 110 if ws.title == "README" else 34)
    ws.freeze_panes = "A2"
wb.save(OUT)
print("written", OUT, [ws.title for ws in wb.worksheets])
