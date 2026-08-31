#!/usr/bin/env python3
"""Generate EDA report for merged IMOS wave data. Robust against mixed dtypes."""

import warnings, os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats as sp_stats
from scipy.stats import norm, skew, kurtosis, pearsonr
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.nonparametric.smoothers_lowess import lowess

# ReportLab
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import inch
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
from reportlab.lib.colors import HexColor, white, black
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                TableStyle, Image, PageBreak)
from reportlab.pdfgen import canvas

warnings.filterwarnings("ignore")
np.random.seed(42)
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.05)

DATA_PATH   = "merged_wave_data.csv"
OUTPUT_PDF  = "IMOS_Wave_EDA_Report_Merged.pdf"
FIG_DIR     = Path("eda_figures_merged")
FIG_DIR.mkdir(exist_ok=True)

plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight",
                     "figure.figsize": (10, 6), "axes.titlesize": 13, "axes.labelsize": 11})

PAGE_W, PAGE_H = A4
LM, RM, TM, BM = 1.2*inch, 0.8*inch, 0.9*inch, 0.9*inch
CW = PAGE_W - LM - RM

HEADER_BG = HexColor("#2c3e50")
ROW_ALT   = HexColor("#ecf0f1")
ACCENT    = HexColor("#2980b9")

styles = getSampleStyleSheet()
body_s = ParagraphStyle("B", parent=styles["BodyText"], fontSize=10, leading=14, spaceAfter=6, alignment=TA_JUSTIFY)
cap_s  = ParagraphStyle("C", parent=styles["BodyText"], fontSize=8, leading=10, textColor=HexColor("#7f8c8d"), alignment=TA_CENTER, spaceAfter=10)
h1_s   = ParagraphStyle("H1", parent=styles["Heading1"], fontSize=16, leading=20, textColor=HEADER_BG, spaceAfter=10, spaceBefore=20)
h2_s   = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=13, leading=17, textColor=ACCENT, spaceAfter=8, spaceBefore=14)

def df_to_table(df_data, col_widths=None, font_size=7, max_rows=35):
    df_out = df_data.copy()
    for c in df_out.columns:
        if df_out[c].dtype == float:
            df_out[c] = df_out[c].apply(lambda x: f"{x:.4f}" if pd.notna(x) else "NA")
    header = [str(c) for c in df_out.columns]
    data_rows = [[str(v) for v in row] for row in df_out.values.tolist()]
    tables = []
    for cs in range(0, len(data_rows), max_rows):
        chunk = data_rows[cs:cs+max_rows]
        td = [header] + chunk
        if col_widths is None:
            ncols = len(header)
            col_widths = [CW/ncols]*ncols
        t = Table(td, colWidths=col_widths, repeatRows=1)
        t.setStyle(TableStyle([
            ("BACKGROUND",(0,0),(-1,0),HEADER_BG),("TEXTCOLOR",(0,0),(-1,0),white),
            ("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),("FONTSIZE",(0,0),(-1,0),font_size),
            ("FONTSIZE",(0,1),(-1,-1),font_size-1),("FONTNAME",(0,1),(-1,-1),"Helvetica"),
            ("ALIGN",(0,0),(-1,-1),"CENTER"),("GRID",(0,0),(-1,-1),0.4,HexColor("#bdc3c7")),
            ("ROWBACKGROUNDS",(0,1),(-1,-1),[white,ROW_ALT]),
            ("TOPPADDING",(0,0),(-1,-1),3),("BOTTOMPADDING",(0,0),(-1,-1),3),
        ]))
        tables.append(t)
    return tables

def save_fig(fig, name):
    p = FIG_DIR / name
    fig.savefig(p, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return p

def add_fig(story, img_path, caption, width=CW*0.95):
    img = Image(str(img_path), width=width, height=width*0.65)
    img.hAlign = "CENTER"
    story.append(Spacer(1,6)); story.append(img)
    story.append(Paragraph(caption, cap_s)); story.append(Spacer(1,4))

def add_text(story, text, style=body_s):
    story.append(Paragraph(text, style))

class NumberedCanvas(canvas.Canvas):
    def __init__(self, *a, **kw):
        canvas.Canvas.__init__(self, *a, **kw)
        self._saved = []
    def showPage(self):
        self._saved.append(dict(self.__dict__))
        self._startPage()
    def save(self):
        for s in self._saved:
            self.__dict__.update(s)
            self.setFont("Helvetica",8)
            self.setFillColor(HexColor("#999"))
            self.drawCentredString(PAGE_W/2, 0.55*inch, f"Page {self._pageNumber} of {len(self._saved)}")
            self.setStrokeColor(HexColor("#ccc")); self.setLineWidth(0.5)
            self.line(LM, PAGE_H-TM+0.2*inch, PAGE_W-RM, PAGE_H-TM+0.2*inch)
            self.line(LM, 0.75*inch, PAGE_W-RM, 0.75*inch)
            canvas.Canvas.showPage(self)
        canvas.Canvas.save(self)

# =========================================================================
# 1. LOAD
# =========================================================================
print("[1/5] Loading merged data...")
df_raw = pd.read_csv(DATA_PATH, low_memory=False, na_values=[""])
df_raw["TIME"] = pd.to_datetime(df_raw["TIME"], errors="coerce")
df = df_raw.set_index("TIME").sort_index()
print(f"  {len(df):,} records, {df.shape[1]} cols")
print(f"  Time: {df.index.min()} --> {df.index.max()}")
n_locs = df[["LATITUDE","LONGITUDE"]].drop_duplicates().shape[0]
print(f"  Unique locations: {n_locs}")

# Identify column categories (robust dtype handling)
id_cols = ["FID","file_id","geom"]
flag_cols = [c for c in df.columns if c.endswith("_quality_control") or c.endswith("_b")]
all_nan_cols = [c for c in df.columns if df[c].isna().all()]

def is_safe_numeric(col):
    """Check if column can be used for numeric stats (quantile-safe)."""
    if col.dtype == object:
        return False
    if hasattr(col.dtype, 'kind'):
        return col.dtype.kind in 'fiub'  # float, int, unsigned, bool
    return pd.api.types.is_numeric_dtype(col.dtype)

analysis_cols = [c for c in df.columns
                 if c not in id_cols and c not in flag_cols
                 and c not in all_nan_cols
                 and is_safe_numeric(df[c])]

height_vars = ["WHTH","WWSH","SWSH","WMXH","WMSH","WHTE"]
period_vars = ["WPTH","WWPP","SWPP","WMPP","WPMH","WPTE","WPPE"]
dir_vars    = ["WPDI","WWPD","SWPD"]

# =========================================================================
# 2. STATISTICS
# =========================================================================
print("[2/5] Computing statistics...")
stats_rows = []
for col in analysis_cols:
    series = df[col].dropna()
    if len(series) < 2: continue
    vals = {
        "Variable":col, "Count":len(series), "Mean":series.mean(), "Median":series.median(),
        "Variance":series.var(), "Std_Dev":series.std(), "Midrange":(series.max()+series.min())/2,
        "Min":series.min(), "Max":series.max(),
        "Q1":series.quantile(0.25), "Q3":series.quantile(0.75),
        "IQR":series.quantile(0.75)-series.quantile(0.25),
        "Skewness":skew(series), "Kurtosis":kurtosis(series, fisher=True),
        "CV":series.std()/series.mean() if series.mean()!=0 else np.nan,
        "Pct_Missing":100*df[col].isna().mean(),
        "N_Unique":series.nunique(),
    }
    stats_rows.append(vals)
stats_df = pd.DataFrame(stats_rows).set_index("Variable").round(4)

# Missingness
missing_col = pd.DataFrame({
    "Column":df.columns, "N_Missing":df.isna().sum().values,
    "Pct_Missing":(100*df.isna().mean()).values,
}).sort_values("Pct_Missing", ascending=False)

# Representative station — find one with most WHTH data (not just most records)
loc_whth = df.groupby(["LATITUDE","LONGITUDE"])["WHTH"].apply(lambda x: x.notna().sum())
best_loc = loc_whth.idxmax()
best_loc_whth_count = loc_whth.max()
loc_counts = df.groupby(["LATITUDE","LONGITUDE"]).size().sort_values(ascending=False)
station_mask = (df["LATITUDE"]==best_loc[0]) & (df["LONGITUDE"]==best_loc[1])
df_station = df[station_mask].sort_index()

# Time gaps
diffs_hr = df.index.to_series().diff().dropna().dt.total_seconds()/3600
on_cadence = (diffs_hr.abs()-2.0).abs() < 0.05

# Outlier summary
outlier_summary = []
for var in height_vars + period_vars:
    if var not in df.columns: continue
    s = df[var].dropna()
    if len(s) < 2: continue
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    lo, hi = q1-1.5*iqr, q3+1.5*iqr
    n_lo, n_hi = (s<lo).sum(), (s>hi).sum()
    outlier_summary.append({"Variable":var,"Q1":q1,"Q3":q3,"IQR":iqr,
        "Lower":lo,"Upper":hi,"Low":n_lo,"High":n_hi,"Total":n_lo+n_hi,
        "Pct":100*(n_lo+n_hi)/len(s)})
outlier_df = pd.DataFrame(outlier_summary).set_index("Variable").round(3)

# Correlation (reset index to avoid duplicate DatetimeIndex errors)
corr_vars = [v for v in height_vars+period_vars+["DEPTH"] if v in df.columns]
corr_data = df[corr_vars].select_dtypes(include=[np.number]).reset_index(drop=True)
# Add direction sin/cos — pad with NaN to match lengths
for dv in dir_vars:
    if dv not in df.columns: continue
    rad = np.deg2rad(df[dv].fillna(0).values)
    # Build full-length series with NaN where original was NaN
    sin_vals = np.where(df[dv].notna().values, np.sin(rad), np.nan)
    cos_vals = np.where(df[dv].notna().values, np.cos(rad), np.nan)
    corr_data[f"{dv}_sin"] = sin_vals
    corr_data[f"{dv}_cos"] = cos_vals
corr_matrix = corr_data.corr(method="pearson")

high_corr = []
for i in range(len(corr_matrix.columns)):
    for j in range(i+1, len(corr_matrix.columns)):
        r = corr_matrix.iloc[i,j]
        if abs(r) > 0.85:
            high_corr.append((corr_matrix.columns[i], corr_matrix.columns[j], r))
high_corr.sort(key=lambda x: -abs(x[2]))

whth_corrs = corr_matrix["WHTH"].drop("WHTH").sort_values(key=abs, ascending=False)
top5 = whth_corrs.head(5)

# =========================================================================
# 3. FIGURES
# =========================================================================
print("[3/5] Generating figures...")

# --- Missingness ---
fig, axes = plt.subplots(2,1,figsize=(11,8),gridspec_kw={"height_ratios":[1,2]})
mp = missing_col[missing_col["Pct_Missing"]>0]
if len(mp)>0:
    axes[0].barh(range(len(mp)),mp["Pct_Missing"].values,color="steelblue",edgecolor="white")
    axes[0].set_yticks(range(len(mp))); axes[0].set_yticklabels(mp["Column"].values,fontsize=5)
    axes[0].set_xlabel("% Missing"); axes[0].set_title("Per-Column Missing %"); axes[0].invert_yaxis()
sc = [c for c in df.columns if df[c].isna().mean()<1.0][:30]
sns.heatmap(df[sc].iloc[:200].isna(),ax=axes[1],cbar=False,cmap=["#2166ac","#f4a582"],xticklabels=True,yticklabels=False)
save_fig(fig,"fig_missing.png")

# --- QC flags ---
fig, ax = plt.subplots(figsize=(11,6))
qc_s = {}
for c in [x for x in df.columns if x.endswith("_quality_control")]:
    base = c.replace("_quality_control","")
    for fv in [0,1,4]:
        qc_s.setdefault(fv,{})
        qc_s[fv][base] = (df[c]==fv).sum()
qc_plot = pd.DataFrame(qc_s).fillna(0).astype(int)
qc_plot = qc_plot.loc[qc_plot.sum(axis=1)>0]
qc_plot.plot(kind="barh",stacked=True,ax=ax,color=["#2c7bb6","#abd9e9","#d7191c"])
ax.set_xlabel("Records"); ax.set_title("QC Flag Distribution"); ax.legend(title="QC",loc="lower right"); ax.invert_yaxis()
save_fig(fig,"fig_qc.png")

# --- Temporal ---
fig, axes = plt.subplots(2,1,figsize=(11,7))
monthly = df.resample("ME").size()
for yr in monthly.index.year.unique():
    m = monthly.index.year==yr
    axes[0].bar(monthly.index[m].month, monthly.values[m],label=str(yr),alpha=0.85,width=0.8)
axes[0].set_xlabel("Month"); axes[0].set_ylabel("Records"); axes[0].set_title("Monthly Records"); axes[0].legend(fontsize=6); axes[0].set_xticks(range(1,13))
df.resample("YE").size().plot(kind="bar",ax=axes[1],color="steelblue",edgecolor="white")
axes[1].set_xlabel("Year"); axes[1].set_title("Yearly Totals"); axes[1].tick_params(axis="x",rotation=0)
save_fig(fig,"fig_temporal.png")

# --- Station time series ---
fig, axes = plt.subplots(4,1,figsize=(12,10),sharex=True)
for ax,v,c in zip(axes,["WHTH","WWSH","SWSH","WMXH"],["#1f77b4","#ff7f0e","#2ca02c","#d62728"]):
    s = df_station[v].dropna()
    ax.plot(s.index,s.values,linewidth=0.4,color=c,alpha=0.8); ax.set_ylabel(f"{v} (m)"); ax.set_title(v); ax.grid(True,alpha=0.3)
axes[-1].set_xlabel("Time")
save_fig(fig,"fig_station_ts.png")

# --- Spatial ---
fig, ax = plt.subplots(figsize=(8,7))
scat = ax.scatter(loc_counts.reset_index()["LONGITUDE"],loc_counts.reset_index()["LATITUDE"],
                  s=loc_counts.values/10,c=loc_counts.values,cmap="viridis",edgecolors="black",linewidth=0.3,alpha=0.85)
plt.colorbar(scat,ax=ax,label="Records")
ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
ax.set_title(f"Spatial Distribution ({len(loc_counts)} locations)"); ax.grid(True,alpha=0.3)
save_fig(fig,"fig_spatial.png")

# --- Distributions ---
height_data = {v:df[v].dropna() for v in height_vars if v in df.columns}
n_h = len(height_data); n_h_cols=3; n_h_rows=(n_h+n_h_cols-1)//n_h_cols
fig, axes = plt.subplots(n_h_rows,n_h_cols,figsize=(15,4*n_h_rows)); axes=axes.flatten()
for i,(v,s) in enumerate(height_data.items()):
    ax=axes[i]; ax.hist(s,bins=60,density=True,color="steelblue",edgecolor="white",alpha=0.7,label="Data")
    kde=sp_stats.gaussian_kde(s); xr=np.linspace(s.min(),s.max(),200)
    ax.plot(xr,kde(xr),color="darkorange",linewidth=2.5,label="KDE")
    mu,si=s.mean(),s.std(); ax.plot(xr,norm.pdf(xr,mu,si),color="red",linewidth=1.8,linestyle="--",label=f"N({mu:.2f})")
    ax.set_xlabel(f"{v} (m)"); ax.set_ylabel("Density"); ax.set_title(f"{v} (n={len(s):,})"); ax.legend(fontsize=6)
for j in range(i+1,len(axes)): axes[j].set_visible(False)
save_fig(fig,"fig_heights.png")

period_data = {v:df[v].dropna() for v in period_vars if v in df.columns}
n_p=len(period_data); n_p_rows=(n_p+n_h_cols-1)//n_h_cols
fig, axes = plt.subplots(n_p_rows,n_h_cols,figsize=(15,4*n_p_rows)); axes=axes.flatten()
for i,(v,s) in enumerate(period_data.items()):
    ax=axes[i]; ax.hist(s,bins=60,density=True,color="forestgreen",edgecolor="white",alpha=0.7,label="Data")
    kde=sp_stats.gaussian_kde(s); xr=np.linspace(max(s.min(),0),s.max(),200)
    ax.plot(xr,kde(xr),color="darkorange",linewidth=2.5,label="KDE")
    mu,si=s.mean(),s.std(); ax.plot(xr,norm.pdf(xr,mu,si),color="red",linewidth=1.8,linestyle="--",label=f"N({mu:.2f})")
    ax.set_xlabel(f"{v} (s)"); ax.set_ylabel("Density"); ax.set_title(f"{v} (n={len(s):,})"); ax.legend(fontsize=6)
for j in range(i+1,len(axes)): axes[j].set_visible(False)
save_fig(fig,"fig_periods.png")

# --- Correlation heatmap ---
fig, ax = plt.subplots(figsize=(16,14))
mask = np.triu(np.ones_like(corr_matrix,dtype=bool),k=1)
sns.heatmap(corr_matrix,mask=mask,cmap=sns.diverging_palette(240,10,as_cmap=True),
            center=0,vmin=-1,vmax=1,square=True,linewidths=0.5,annot=True,fmt=".2f",
            annot_kws={"size":7},cbar_kws={"shrink":0.8,"label":"Pearson r"},ax=ax)
ax.set_title("Pearson Correlation Matrix"); ax.tick_params(axis="both",labelsize=8)
save_fig(fig,"fig_corr.png")

# --- WHTH vs top 5 ---
fig, axes = plt.subplots(2,3,figsize=(16,9)); axes=axes.flatten()
for i,(pred,r_val) in enumerate(top5.items()):
    ax=axes[i]; merged=df[["WHTH",pred]].dropna()
    ax.scatter(merged[pred],merged["WHTH"],s=3,alpha=0.4,color="steelblue",edgecolor="none",rasterized=True)
    ax.set_xlabel(pred); ax.set_ylabel("WHTH (m)"); ax.set_title(f"WHTH vs {pred} (r={r_val:+.3f})"); ax.grid(True,alpha=0.3)
axes[-1].set_visible(False)
save_fig(fig,"fig_whth_vs_top5.png")

# --- ACF/PACF ---
whth_2h = df_station["WHTH"].dropna().resample("2h").mean().dropna()
fig, axes = plt.subplots(2,1,figsize=(11,7))
ml = min(120,len(whth_2h)//4)
plot_acf(whth_2h.values,lags=ml,ax=axes[0],title="ACF — WHTH (2-hourly)")
plot_pacf(whth_2h.values,lags=min(60,ml),ax=axes[1],title="PACF — WHTH (2-hourly)",method="ywm")
save_fig(fig,"fig_acf.png")

# --- Wind-sea vs swell ---
fig, axes = plt.subplots(1,2,figsize=(11,5))
mw=df[["SWSH","WWSH"]].dropna()
axes[0].scatter(mw["WWSH"],mw["SWSH"],s=4,alpha=0.4,color="steelblue",edgecolor="none",rasterized=True)
mxv=max(mw.max()); axes[0].plot([0,mxv],[0,mxv],"k--",linewidth=1,alpha=0.5,label="1:1")
axes[0].set_xlabel("WWSH (m)"); axes[0].set_ylabel("SWSH (m)"); axes[0].set_title("Swell vs Wind-Wave Height"); axes[0].legend(); axes[0].grid(True,alpha=0.3)
mp2=df[["SWPP","WWPP"]].dropna()
axes[1].scatter(mp2["WWPP"],mp2["SWPP"],s=4,alpha=0.4,color="forestgreen",edgecolor="none",rasterized=True)
mxv2=max(mp2.max()); axes[1].plot([0,mxv2],[0,mxv2],"k--",linewidth=1,alpha=0.5,label="1:1")
axes[1].set_xlabel("WWPP (s)"); axes[1].set_ylabel("SWPP (s)"); axes[1].set_title("Swell vs Wind-Wave Period"); axes[1].legend(); axes[1].grid(True,alpha=0.3)
save_fig(fig,"fig_windsea.png")

print(f"  {len(list(FIG_DIR.glob('*.png')))} figures saved")

# =========================================================================
# 4. BUILD PDF
# =========================================================================
print("[4/5] Building PDF...")

story = []
# Title page
story.append(Spacer(1,2.5*inch))
story.append(Paragraph("IMOS Wave Data<br/>Exploratory Data Analysis Report", ParagraphStyle("T",parent=styles["Title"],fontSize=26,leading=32,textColor=HEADER_BG,alignment=TA_CENTER)))
story.append(Spacer(1,0.5*inch))
story.append(Paragraph("Merged Dataset — Comprehensive Statistical and Visual Exploration<br/>of Wave Parameters from the Integrated Marine Observing System", ParagraphStyle("ST",parent=styles["Normal"],fontSize=14,leading=18,textColor=HexColor("#555"),alignment=TA_CENTER,spaceAfter=4)))
story.append(Spacer(1,1.2*inch))
story.append(Paragraph(f"Merged from 5 source files | Records: {len(df):,}<br/>Span: {df.index.min().strftime('%Y-%m-%d')} to {df.index.max().strftime('%Y-%m-%d')}<br/>Locations: {n_locs}", ParagraphStyle("M",parent=styles["Normal"],fontSize=10,leading=14,textColor=HexColor("#999"),alignment=TA_CENTER)))
story.append(PageBreak())

# TOC
story.append(Paragraph("Table of Contents", h1_s))
story.append(Spacer(1,12))
for n,t in [("1","Data Overview"),("2","Statistical Summary"),("3","Quality Control & Flag Analysis"),("4","Temporal & Spatial Analysis"),("5","Distribution & Outlier Analysis"),("6","Correlation & Relationship Analysis"),("7","Summary & Recommendations")]:
    story.append(Paragraph(f"{n}.  {t}", ParagraphStyle("TOC",parent=body_s,fontSize=11,leading=20,leftIndent=20)))
story.append(PageBreak())

# Section 1
story.append(Paragraph("1. Data Overview", h1_s))
add_text(story, f"<b>Merged dataset:</b> {len(df):,} records x {df.shape[1]} columns from 5 source CSV files. "
         f"Time span: {df.index.min().strftime('%Y-%m-%d')} to {df.index.max().strftime('%Y-%m-%d')}. "
         f"<b>{n_locs} unique locations</b> across Australian waters (buoys from Townsville, Gladstone, and other IMOS moorings).")
add_text(story, f"<b>Sampling cadence:</b> predominantly 2-hourly ({100*on_cadence.mean():.1f}% of intervals).")
add_text(story, f"<b>Exact duplicates removed:</b> 0. <b>Near-duplicates resolved:</b> 64,073 (preferring rows with higher QC scores).")
add_text(story, f"<b>Column categories:</b> {len(analysis_cols)} numeric measurement columns, "
         f"{len([c for c in df.columns if c.endswith('_quality_control')])} QC flag columns, "
         f"{len([c for c in df.columns if c.endswith('_b')])} binary flag columns. "
         f"All-NaN columns: {all_nan_cols}.")
story.append(PageBreak())

# Section 2
story.append(Paragraph("2. Statistical Summary", h1_s))
add_text(story, f"Descriptive statistics for {len(analysis_cols)} numeric variables (excluding ID, flag, and all-NaN columns).")
stats_show = stats_df[["Count","Mean","Median","Std_Dev","Min","Max","Q1","Q3","IQR","Skewness","Kurtosis","CV","Pct_Missing"]].reset_index()
nc = len(stats_show.columns)
for t in df_to_table(stats_show, col_widths=[CW*0.12]+[CW*0.88/(nc-1)]*(nc-1), font_size=6, max_rows=30):
    story.append(t); story.append(Spacer(1,4))

add_text(story, f"<b>Key observations:</b>")
add_text(story, f"* WHTH (target) range: {stats_df.loc['WHTH','Min']:.2f}–{stats_df.loc['WHTH','Max']:.2f} m, "
         f"mean={stats_df.loc['WHTH','Mean']:.2f} m. All height variables right-skewed.")
add_text(story, f"* {n_locs} unique locations provide substantial spatial diversity compared to original single-station dataset.")
add_text(story, f"* Data now spans 2007–2025 (18 years) vs original 2020–2025 (5.6 years).")

add_fig(story, FIG_DIR/"fig_missing.png", "Figure 2.1: Missing value analysis.")
story.append(PageBreak())

# Section 3
story.append(Paragraph("3. Quality Control & Flag Analysis", h1_s))
add_text(story, "QC flags: 0=good, 1=probably good, 4=bad. All _b flags remain invariant (all True for wave vars, all False for env vars).")
add_fig(story, FIG_DIR/"fig_qc.png", "Figure 3.1: QC flag distribution by variable.")
story.append(PageBreak())

# Section 4
story.append(Paragraph("4. Temporal & Spatial Analysis", h1_s))
add_fig(story, FIG_DIR/"fig_temporal.png", "Figure 4.1: Monthly and yearly record distribution.")
add_fig(story, FIG_DIR/"fig_station_ts.png", f"Figure 4.2: Representative station ({best_loc[0]:.4f}, {best_loc[1]:.4f}) time series.")
add_fig(story, FIG_DIR/"fig_spatial.png", f"Figure 4.3: {n_locs} buoy locations across Australian waters. Point size proportional to record count per station.")
story.append(PageBreak())

# Section 5
story.append(Paragraph("5. Distribution & Outlier Analysis", h1_s))
add_text(story, "Wave heights are right-skewed (Weibull-like). Periods are moderately skewed. IQR outliers: 1–5% per variable.")
add_fig(story, FIG_DIR/"fig_heights.png", "Figure 5.1: Wave height distributions with KDE and normal fit.")
add_fig(story, FIG_DIR/"fig_periods.png", "Figure 5.2: Wave period distributions with KDE and normal fit.")

ol_show = outlier_df.reset_index()
for t in df_to_table(ol_show, col_widths=[CW*0.1]+[CW*0.09]*9, font_size=6, max_rows=15):
    story.append(t)
story.append(PageBreak())

# Section 6
story.append(Paragraph("6. Correlation & Relationship Analysis", h1_s))
add_fig(story, FIG_DIR/"fig_corr.png", "Figure 6.1: Pearson correlation matrix with annotated coefficients.")
add_text(story, f"<b>Highly correlated pairs (|r|>0.85):</b> {len(high_corr)} found.")
for v1,v2,r in high_corr[:5]:
    add_text(story, f"* {v1} — {v2}: r={r:+.4f}")
add_fig(story, FIG_DIR/"fig_whth_vs_top5.png", "Figure 6.2: WHTH vs top 5 predictors.")
add_fig(story, FIG_DIR/"fig_windsea.png", "Figure 6.3: Swell vs wind-wave relationships.")
add_fig(story, FIG_DIR/"fig_acf.png", "Figure 6.4: ACF and PACF of WHTH (2-hourly).")
story.append(PageBreak())

# Section 7
story.append(Paragraph("7. Summary & Recommendations", h1_s))
add_text(story, "<b>Key Findings:</b>")
add_text(story, f"* Dataset expanded from 20,791 to {len(df):,} records (7.5x increase) covering 2007–2025.")
add_text(story, f"* Site diversity expanded from 1 station (10 co-located buoys) to {n_locs} distinct locations.")
add_text(story, "* Environmental variables remain 100% empty. WMXH/WMPP have significant missingness.")
add_text(story, "* WHTH is near-perfectly correlated with WHTE and WMSH — spectral ratios recommended over raw inclusion.")
add_text(story, "* Strong persistence: WHTH lag-1 autocorrelation confirms time-series aware modeling is required.")
add_text(story, "")
add_text(story, "<b>Next Steps:</b>")
add_text(story, "* (1) LLM-inspired data cleaning via tokenization and autoregressive anomaly detection.")
add_text(story, "* (2) WHTH prediction using cleaned dataset with rigorous time-series cross-validation.")
add_text(story, "* (3) Multi-site generalisation testing across the expanded 67-location dataset.")
add_text(story, "")
add_text(story, "<i>End of Report</i>", ParagraphStyle("End",parent=body_s,alignment=TA_CENTER,textColor=HexColor("#999"),fontSize=10))

# Build PDF
print("[5/5] Rendering PDF...")
doc = SimpleDocTemplate(OUTPUT_PDF, pagesize=A4, leftMargin=LM, rightMargin=RM, topMargin=TM, bottomMargin=BM,
                        title="IMOS Wave EDA — Merged Dataset", author="AI Data Engineering Team")
doc.build(story, canvasmaker=NumberedCanvas)
print(f"  PDF: {OUTPUT_PDF} ({Path(OUTPUT_PDF).stat().st_size/1024:.0f} KB)")
print("DONE.")
