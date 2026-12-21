import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ── data ────────────────────────────────────────────────────────────────
# Vera Rubin NVL72 Dynamo SGLang FP4 (InferenceX, 2026-12-18), conc1 TP4, 4 chips
VR   = {"x": 709.0, "y": 57.255, "total_chip": 5927.0}
# ATOM C1 baseline, MI455X gfx1250, measured 1-hr agentic run (today), conc1 TP4, 4 chips
ATOM = {"x": 189.0, "y": 220.3/4.0}  # system output 220.3 tok/s / 4 chips = 55.1 tok/s/chip
TARGET = 700.0

fig, ax = plt.subplots(figsize=(9, 5.6), dpi=150)
fig.patch.set_facecolor("white")
ax.set_facecolor("white")

# target line
ax.axvline(TARGET, color="#999999", ls=":", lw=1.4, zorder=1)
ax.text(TARGET-8, 5, "700 target", color="#777777", fontsize=9, ha="right", va="bottom", rotation=90)

# points
ax.scatter([VR["x"]],   [VR["y"]],   s=190, color="#2e8b57", zorder=5, edgecolor="white", linewidth=1.5)
ax.scatter([ATOM["x"]], [ATOM["y"]], s=190, color="#2f6fed", zorder=5, edgecolor="white", linewidth=1.5)

ax.annotate("Vera Rubin NVL72\n709 tok/s/user  ·  57.3 tok/s/chip (out)",
            (VR["x"], VR["y"]), textcoords="offset points", xytext=(-12, 14),
            ha="right", fontsize=9.5, color="#2e8b57", fontweight="bold")
ax.annotate("ATOM C1 baseline\n189 tok/s/user  ·  55.1 tok/s/chip (out)",
            (ATOM["x"], ATOM["y"]), textcoords="offset points", xytext=(14, -28),
            ha="left", fontsize=9.5, color="#2f6fed", fontweight="bold")

# gap arrow
ax.annotate("", xy=(TARGET-6, ATOM["y"]), xytext=(ATOM["x"]+10, ATOM["y"]),
            arrowprops=dict(arrowstyle="->", color="#b0b0b0", lw=1.2))
ax.text((ATOM["x"]+TARGET)/2, ATOM["y"]+2.0, "3.75x interactivity gap",
        color="#888888", fontsize=9, ha="center")

ax.set_xlim(0, 820)
ax.set_ylim(0, 75)
ax.set_xlabel("P90 Interactivity  (tok/s/user)", fontsize=11, fontweight="bold")
ax.set_ylabel("Output token throughput per chip  (tok/s/chip)", fontsize=11, fontweight="bold")
ax.set_title("Qwen3.8-Flash-Next 176B (FP4) - Interactivity Pareto, Agentic conc 1",
             fontsize=12.5, fontweight="bold", pad=12)
ax.grid(True, color="#e8e8e8", lw=0.8)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)

legend = [Line2D([0],[0], marker="o", color="w", markerfacecolor="#2e8b57", markersize=12, label="Vera Rubin"),
          Line2D([0],[0], marker="o", color="w", markerfacecolor="#2f6fed", markersize=12, label="ATOM C1 baseline")]
ax.legend(handles=legend, loc="upper left", frameon=True, fontsize=10)

cap = ("Both: conc 1, TP4, 4 chips, FP4.  X = P90 interactivity; Y = output token throughput per chip (comparable serving rate).  "
       "Vera Rubin: InferenceX 2026-12-18 (total tok/s/chip 5927, input-dominated).  "
       "ATOM: MI455X gfx1250, 1-hr AgentX cc-traces-weka-062126, separate kernels (no monokernel / no GEMM tuning).")
fig.text(0.5, -0.02, cap, ha="center", va="top", fontsize=7.3, color="#777777", wrap=True)

fig.tight_layout()
fig.savefig("/smoke/pareto.png", bbox_inches="tight", facecolor="white")
print("saved /smoke/pareto.png")
