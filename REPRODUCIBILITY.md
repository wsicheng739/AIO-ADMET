# Supporting Information: Reproducibility File Inventory

*AIO Part I: Interpretable ADMET Prediction for Cyclic Peptides and Macrocycles*

This inventory identifies the public files used to inspect the reported results and the separate access provided for peer review. Paths within `data.zip` are relative to the extracted archive root. This file contains no license or decryption keys.

## Public deposits

| Resource | Location | Contents |
| --- | --- | --- |
| Zenodo | [DOI: 10.5281/zenodo.23486930](https://doi.org/10.5281/zenodo.23486930) | `data.zip` contains datasets, validation inputs, graph caches, segment bundles, aligned features, and expected predictions. `encrypted_models.zip` contains six encrypted model packages. |
| GitHub | [AIO-ADMET](https://github.com/wsicheng739/AIO-ADMET) | Inference entry points, endpoint configurations, selected saved results, analysis notebooks, plotting code, and `requirements.txt`. |

## File inventory by analysis

### Macrocycle pretraining data preparation

- Source datasets: `data/pretrain_data/dataset/` (CyclicPepedia, CycPeptMPDB, Macrocycle-DB, and NPMMP) in Zenodo `data.zip`.
- Processing: `data/pretrain_data/define_macrocycles.py` and `data/pretrain_data/merge_analysis.ipynb` in Zenodo `data.zip`.
- Scope: these files document the source data and preparation workflow. The deposited package does not contain an independently executable pretraining workflow.

### PAMPA validation

- Validation input: `data/permeability_data/dataset/pampa_fixed_test.csv`.
- Structural inputs: `data/permeability_data/pampa_cache/graph_pt_files.tar.gz`, `admet_segment_bundle_test_only.pkl`, and `peptide_features_model_aligned.csv`.
- Model: `encrypted_models/pampa.encpkg` in Zenodo `encrypted_models.zip`.
- Code and saved results: GitHub `predict_pampa.py` and `run_test/pampa/test_10fold_mean_prediction_summary.json`.
- Data preparation: notebooks under `data/permeability_data/` in Zenodo `data.zip`.

### PharmaBench human liver microsomal clearance

- Datasets and split: `data/small_mol_PharmaBench/hum_mic_cl_reg_final_data.csv`, `train.csv`, and `test.csv`.
- Structural inputs: `data/small_mol_PharmaBench/cache/graph_pt_files.tar.gz`, `admet_segment_bundle_test_only.pkl`, and `peptide_features_model_aligned.csv`.
- Model: `encrypted_models/small_mol_PharmaBench.encpkg`.
- Code and saved results: GitHub `predict_small_mol.py` and `run_test/small_mol_PharmaBench/test_metrics_summary.json`.
- Data preparation: `data/small_mol_PharmaBench/data_prep.ipynb` in Zenodo `data.zip`.

### Five external cases

- Validation input: `data/external_five_case/input.csv`.
- Structural inputs: `data/external_five_case/cache/graph_pt_files.tar.gz`, `admet_segment_bundle_simplified.pkl`, and `peptide_features_model_aligned.csv`.
- Expected predictions: `data/external_five_case/expected/{bioavailability,caco2,terminal_t_half,unbound_fraction}/predictions.csv`.
- Models: corresponding `.encpkg` files in `encrypted_models.zip`.
- Code, configurations, and saved results: GitHub `predict_five_external_cases.py`, `configs/properties/{bioavailability,caco2,terminal_t_half,unbound_fraction}.json`, and `run_test/external_cases/`.

### Comparison and interpretation analyses

- Comparison inputs: GitHub `fig_reproduce/external_raw/` and `fig_reproduce/nonspecific_binding_dataset/`.
- Analysis: GitHub `fig_reproduce/figure3_table2_reproduced.ipynb`, `nonspecific_binding_for_clearance.ipynb`, and `plot_for_icotrokinra_F.py`.
- Saved external-case attribution and segmentation outputs: GitHub `run_test/external_cases/`.