#!/usr/bin/env python3
"""Generate the directed-aging theory framework diagram using Gemini (skill.md Workflow 1).

Run:  export GEMINI_API_KEY=...   &&   python3 gen_fig_framework.py
Produces figures/fig_framework_attempt{1,2,3}.png — review and pick the best,
then save as figures/fig_framework.png and \\includegraphics it in the paper.
"""
import os, sys, time
try:
    from google import genai
except ImportError:
    print("Install:  pip install google-genai"); sys.exit(1)

API_KEY = os.environ.get("GEMINI_API_KEY")
if not API_KEY:
    print("ERROR: set GEMINI_API_KEY (https://aistudio.google.com/apikey)"); sys.exit(1)

MODEL = "gemini-3-pro-image-preview"
OUTDIR = os.path.dirname(os.path.abspath(__file__))
client = genai.Client(api_key=API_KEY)

PROMPT = r"""
=== 1. FRAMING ===
Create a Modern-Minimal-style technical framework diagram for a Continuum Mechanics
and Thermodynamics (Springer) journal paper. The diagram should feel clean, confident,
and authoritative: a single left-to-right pipeline, five labelled stages, generous
whitespace, no decoration. 3:1 wide aspect ratio, suitable for a full-page-width figure.
It illustrates a continuum thermodynamic theory of "directed aging" in which an elastic
stiffness tensor relaxes toward a strain-selected target.

=== 2. VISUAL STYLE — MODERN MINIMAL ===
- Ultra-clean geometric shapes with crisp edges.
- Bold desaturated color blocks as full section backgrounds (NOT thin accent bars):
  slate blue (#E8EDF2), warm sand (#F5F0E8), cool mint (#E8F2EE), pale rose (#F7ECEA).
- Component boxes have rounded corners (12px), NO visible border; they float on the
  section background with a subtle soft shadow (1px offset, 4px blur, rgba(0,0,0,0.06)).
- ONE accent color per stage, used sparingly on the stage's key element only:
  deep teal #2A9D8F, burnt coral #E76F51, gold #E9C46A, deep navy-teal #264653.
- Arrows thin (1.5px), dark gray #6B7280, small filled circle at source, clean arrowhead
  at target. NOT thick colored arrows.
- Typography: clean sans-serif, stage titles 600 weight in small-caps with letter spacing,
  body 400 weight; labels INSIDE boxes.
- At least 24px whitespace between elements. Pure-white page margin around the panels.
- NO icons, NO clip art, NO gradients, NO 3D — let the structure speak.

=== 3. COLOR PALETTE (Ocean Dusk) ===
#264653 deep teal (titles, key borders) | #2A9D8F teal | #E9C46A gold | #F4A261 sandy
orange | #E76F51 burnt coral (the "prediction/output" accent) | section fills as above |
arrows #6B7280 | body text #333333.

=== 4. LAYOUT (five stages, left to right) ===
STAGE 1 — small-caps title "DISCRETE BENCHMARK", slate-blue background panel. One white box:
  "Disordered spring network" with three stacked sub-lines inside in small gray text:
  "central-force bonds, Z=4.5", "energy-proportional aging (no target)", "measures B, G, full Kelvin C".
  Below it a tiny inline 2-line legend: "mode-selectivity R_log~1.7" and "shear split nu_par != nu_perp".

STAGE 2 — small-caps title "CONTINUUM STATE", warm-sand background panel. One white box:
  "Stiffness as internal variable" with sub-lines: "z = log( Cref^-1/2 C Cref^-1/2 )",
  "cone-admissible (log-Kelvin)", "B = Bg e^b > 0 always".

STAGE 3 — small-caps title "STRAIN-SELECTED TARGET", cool-mint background panel. One white box
  with a deep-teal key border: "Effective free energy  psi_eff = 1/2 C(z):[ eps(x)eps + q(eps) ] + phi_z(z)"
  and two sub-lines: "disorder closure q(eps) = alpha_d (tr eps)^2 P_dev  ->  finite R_log",
  "target C*: phi'(C*) = -1/2 eps(x)eps".

STAGE 4 — small-caps title "DISSIPATIVE RELAXATION", pale-rose background panel. One white box:
  "GSM gradient flow   z_dot = M_z A_z,   A_z = -d psi_eff / dz" with sub-lines:
  "dissipation D = A_z : M_z : A_z >= 0", "Lyapunov-stable; converges to C*".
  A small dashed gray loop arrow on this box labelled "relaxes toward target".

STAGE 5 — small-caps title "ENGINEERING DEMONSTRATION", slate-blue background panel. One white
  box "Finite-element metamaterial" with sub-lines: "per-element GSM flow", "graded Poisson field nu(x)",
  "stress sigma = d psi_eff / d eps". The box header in burnt coral (#E76F51) as the output accent.

Below the whole pipeline, a single full-width thin caption strip in gray small text:
  "thermodynamically consistent  |  validated against disorder  |  calibrated  |  deployed in FE".

=== 5. CONNECTIONS ===
- Thin gray arrow STAGE 1 -> STAGE 2, label "abstracts to".
- Thin gray arrow STAGE 2 -> STAGE 3, label "free energy".
- Thin gray arrow STAGE 3 -> STAGE 4, label "drives".
- Thin gray arrow STAGE 4 -> STAGE 5, label "calibrate + deploy".
- One dashed gray feedback arrow from STAGE 4 back to STAGE 1, label
  "reduced-load recovery: predicted, forbidden by monotone damage".
- The dashed loop inside STAGE 4 (see layout) labelled "relaxes toward target".
All arrows: 1.5px, #6B7280, filled circle at source, arrowhead at target.

=== 6. CONSTRAINTS ===
- SPELL EVERY LABEL EXACTLY as written above; do not paraphrase or rearrange.
- Render the math expressions as plain inline text exactly as given.
- NO icons, NO clip art, NO photorealism, NO gradients, NO 3D bevels, NO drop-shadow on text.
- At most the four accent colors plus the section fills plus gray; white-dominant.
- Five stages only, strictly left to right, evenly spaced.
"""


def generate(attempt):
    print(f"\n{'='*60}\nAttempt {attempt}\n{'='*60}")
    try:
        resp = client.models.generate_content(
            model=MODEL, contents=PROMPT,
            config=genai.types.GenerateContentConfig(response_modalities=["IMAGE", "TEXT"]))
        out = os.path.join(OUTDIR, f"fig_framework_attempt{attempt}.png")
        for part in resp.candidates[0].content.parts:
            if part.inline_data:
                open(out, "wb").write(part.inline_data.data)
                print(f"Saved: {out} ({os.path.getsize(out):,} bytes)"); return out
            elif part.text:
                print("Text:", part.text[:300])
        print("WARNING: no image in response"); return None
    except Exception as e:
        print("ERROR:", e); return None


def main():
    got = []
    for i in range(1, 4):
        if i > 1: time.sleep(2)
        p = generate(i)
        if p: got.append(p)
    print(f"\nGenerated {len(got)} attempts." if got else "All attempts failed!")


if __name__ == "__main__":
    main()
