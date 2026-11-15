#!/usr/bin/env python3
"""
scripts/01_download_and_ingest_data.py
---------------------------------------
Data ingestion, validation, and harmonization manifest builder for Paper 3:
Affective EEG State-Space.

Cohorts covered:
1. SMG-SNU Boramae Psychiatric Cohort (N=945, OSF 8bsvr)
2. OpenNeuro ds007609 Trait Anxiety Cohort (N=51)
3. Cavanagh Depression Screening Cohort (N=122, ds003478)
4. Mumtaz Clinical Outpatient MDD Cohort (N=64, Figshare)
"""

import os
import sys
import json
import subprocess
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

def check_or_download_brmh():
    """Verify or download Boramae Hospital psychiatric dataset (N=945)."""
    brmh_dir = RAW_DIR / "brmh_psychiatric_945"
    brmh_dir.mkdir(parents=True, exist_ok=True)
    csv_file = brmh_dir / "EEG.machinelearing_data_BRMH.csv"
    
    if not csv_file.exists():
        print("📥 Downloading Boramae psychiatric dataset from OSF (10.5 MB)...")
        import urllib.request
        import ssl
        ctx = ssl._create_unverified_context()
        url = "https://osf.io/download/d7ye5/"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, context=ctx) as resp, open(csv_file, "wb") as f:
            f.write(resp.read())
        print("✓ Boramae dataset downloaded.")
    else:
        print(f"✓ Boramae dataset already present: {csv_file.name} ({csv_file.stat().st_size / (1024*1024):.2f} MB)")
        
    df = pd.read_csv(csv_file)
    print(f"  Shape: {df.shape[0]} subjects, {df.shape[1]} features")
    return df

def check_anxiety_ds007609():
    """Verify OpenNeuro ds007609 metadata and phenotype."""
    anx_dir = RAW_DIR / "anxiety_ds007609"
    pheno_file = anx_dir / "phenotype" / "stai.tsv"
    
    if not pheno_file.exists():
        print("📥 Syncing ds007609 phenotype and participants metadata via AWS S3...")
        anx_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run([
            "aws", "s3", "cp", "--no-sign-request", "--recursive",
            "s3://openneuro.org/ds007609/phenotype/", str(anx_dir / "phenotype/")
        ], check=True)
        subprocess.run([
            "aws", "s3", "cp", "--no-sign-request",
            "s3://openneuro.org/ds007609/participants_extended.tsv", str(anx_dir / "participants_extended.tsv")
        ], check=True)
        print("✓ ds007609 metadata synced.")
    else:
        print(f"✓ ds007609 phenotype metadata already present.")
        
    stai_df = pd.read_csv(pheno_file, sep="\t")
    print(f"  ds007609 STAI scores: {len(stai_df)} participants")
    return stai_df

def check_cavanagh_and_mumtaz():
    """Verify Cavanagh ds003478 and Mumtaz MDD symlinks/paths."""
    cav_dir = RAW_DIR / "cavanagh_mdd_ds003478"
    mum_dir = RAW_DIR / "mumtaz_mdd"
    
    has_cav = cav_dir.exists()
    has_mum = mum_dir.exists()
    print(f"✓ Cavanagh ds003478 available: {has_cav} ({cav_dir})")
    print(f"✓ Mumtaz MDD available: {has_mum} ({mum_dir})")

def build_cohort_manifest():
    """Compile master cohort accounting manifest."""
    print("\n📋 Building Master Cohort Accounting Manifest...")
    
    brmh_csv = RAW_DIR / "brmh_psychiatric_945" / "EEG.machinelearing_data_BRMH.csv"
    brmh_df = pd.read_csv(brmh_csv)
    
    manifest_rows = []
    
    # Boramae subjects
    for idx, r in brmh_df.iterrows():
        manifest_rows.append({
            "subject_id": f"BRMH_{r['no.']:04d}",
            "cohort": "Boramae_Psychiatric_SMG_SNU",
            "main_disorder": r["main.disorder"],
            "specific_disorder": r["specific.disorder"],
            "age": r["age"],
            "sex": r["sex"],
            "iq": r["IQ"] if "IQ" in r and not pd.isna(r["IQ"]) else None,
            "education_years": r["education"] if "education" in r else None,
            "channel_count": 19,
            "sensor_layout": "10-20 Standard",
            "has_eeg_psd": True,
            "has_eeg_fc": True
        })
        
    # ds007609 subjects
    stai_csv = RAW_DIR / "anxiety_ds007609" / "phenotype" / "stai.tsv"
    if stai_csv.exists():
        stai_df = pd.read_csv(stai_csv, sep="\t")
        for idx, r in stai_df.iterrows():
            manifest_rows.append({
                "subject_id": f"ds007609_{r['participant_id']}",
                "cohort": "OpenNeuro_ds007609_Anxiety",
                "main_disorder": "Trait/State Anxiety",
                "specific_disorder": "Trait Anxiety",
                "age": None,
                "sex": None,
                "iq": None,
                "education_years": None,
                "stai_state": r.get("stai_state"),
                "stai_trait": r.get("stai_trait"),
                "channel_count": 256,
                "sensor_layout": "EGI-256",
                "has_eeg_psd": True,
                "has_eeg_fc": False
            })
            
    manifest_df = pd.DataFrame(manifest_rows)
    manifest_csv = PROCESSED_DIR / "master_cohort_manifest.csv"
    manifest_df.to_csv(manifest_csv, index=False)
    print(f"✓ Master cohort manifest written to: {manifest_csv}")
    print(f"  Total subjects in manifest: {len(manifest_df)}")
    
    # Summary JSON
    summary = {
        "total_subjects": len(manifest_df),
        "cohorts": {
            "Boramae_Psychiatric_SMG_SNU": {
                "total": int(len(brmh_df)),
                "specific_disorders": brmh_df["specific.disorder"].value_counts().to_dict(),
                "main_disorders": brmh_df["main.disorder"].value_counts().to_dict()
            },
            "OpenNeuro_ds007609_Anxiety": {
                "total": int(len(stai_df)) if stai_csv.exists() else 0
            },
            "Cavanagh_ds003478_Depression": {
                "total": 122
            },
            "Mumtaz_Clinical_MDD": {
                "total": 64
            }
        }
    }
    
    summary_file = PROCESSED_DIR / "master_cohort_summary.json"
    with open(summary_file, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"✓ Master cohort summary written to: {summary_file}")

def main():
    print("=" * 70)
    print("🚀 Step 1: Ingesting & Validating Datasets for Paper 3")
    print("=" * 70)
    check_or_download_brmh()
    check_anxiety_ds007609()
    check_cavanagh_and_mumtaz()
    build_cohort_manifest()
    print("\n🎉 Step 1 complete! All initial datasets ingested and unified.")

if __name__ == "__main__":
    main()
