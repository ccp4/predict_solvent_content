# predict_solvent_content

Machine learning and analytical baselines for predicting macromolecular crystal solvent content (%) from X-ray diffraction normalized Patterson ($E^2$) maps.

## End-to-End Pipeline

0. **Build a Non-Redundant PDB-Wide Dataset (`build_dataset.py`)**
   Queries the RCSB Search API for X-ray, protein-only entries with deposited structure factors (≤ 3.5 Å), caches per-entry metadata from the RCSB GraphQL API and RCSB's MMseqs2 30% sequence clusters, then removes redundancy at the crystal-form level: entries are grouped into families by the sorted set of 30% clusters of their protein entities, and each family is split into crystal forms by leader clustering on the Niggli-reduced primitive cell (same point group + centring, lengths within 3%, |cos angle| within 0.05). The best entry of each form (resolution, R-free, modelled fraction) is kept (~77.5k forms from ~175k entries). Families are not capped by default (`--max-forms-per-family N` keeps the N most diverse forms); instead pass `--family-weights dataset_build/manifest.tsv` to `train.py` / `train_descriptors.py` to weight each entry by `1/n_family^0.5` (`--family-weight-power`), multiplied into the label-density weights. Each selected entry gets a `component` (split group) in `manifest.tsv`: families are linked through shared 30% clusters, ignoring "hub" clusters that pair with ≥ 10 other clusters (antibodies, nanobodies, ubiquitin, calmodulin, β2m/MHC, ...), which would otherwise chain ~20% of the PDB into one group. Metadata filters (R-free, twinning, low-resolution limit, modelled fraction, header solvent %) run before anything is downloaded; `select` is offline and can be re-tuned freely:
   ```bash
   python build_dataset.py fetch --work-dir dataset_build --released-before 2026-11-18
   python build_dataset.py select --work-dir dataset_build   # prints summary.txt
   # later: python split_and_baselines.py --results results.tsv --groups dataset_build/manifest.tsv ...
   python build_dataset.py download --work-dir dataset_build --out-dir pdb_data --workers 8
   # or, with local copies (divided <mid>/ layout, e.g. mmCIF/al/1al0.cif.gz, structure_factors/al/r1al0sf.ent.gz);
   # files not found locally are downloaded from RCSB into --out-dir (--no-download to only list them in link_missing.tsv):
   python build_dataset.py link --work-dir dataset_build --out-dir pdb_data --coord-root /mirror/divided/mmCIF --sf-root /mirror/divided/structure_factors --workers 8
   python getsolv.py pdb_data/coord_files.txt            # labels -> results.tsv
   python generate_slices.py pdb_data/sf_files.txt --output-dir slices_128 --metadata-out slice_metadata.tsv
   ```

1. **Generate Compact 12-Slice Stacks (`generate_slices.py`) or 3D Grids (`generate_maps.py`)**
   Computes normalised $E^2$ Patterson maps with `gemmi` from `.mtz`, `.cif`, or `.map(.gz)` files, applies a uniform resolution cutoff (`--d-min 3.5` Å), masks periodic & Bravais-centering origin spheres (`r < 4.0` Å), and Z-score normalises non-origin density. Choose either **12 crystallographic `128 × 128` 2D slices** (`384 KB`/crystal: 6 icosahedral central planes + 3 fractional Harker/mid-cell planes + 3 RMS intermolecular slabs) or full `128³` 3D grids (`4 MB`/crystal):
   ```bash
   python generate_slices.py sf_files.txt --output-dir slices_128 --metadata-out slice_metadata.tsv --workers 8
   # Or full 3D grids:
   python generate_maps.py sf_files.txt --output-dir maps_128 --metadata-out map_metadata.tsv
   ```

2. **Cluster at <30% Sequence Identity & Run Baselines (`split_and_baselines.py`)**
   Groups homologous proteins (`<30%` sequence identity + crystal-form grouping), writes stratified `training_data.txt`, `validation_data.txt`, and `test_data.txt`, and benchmarks **Baseline A** (metadata-only ML + $d_{\min}$ confounder check) and **Baseline B** (analytical Matthews / Kantardjieff & Rupp probability):
   ```bash
   python split_and_baselines.py --results results.tsv --fasta curated_sequences.fasta --map-metadata map_metadata.tsv --map-dir maps_128
   ```

3. **Extract 3D Patterson + Pre-Phasing Diffraction Descriptors & Train Tree Ensembles (`generate_descriptors.py`, `train_descriptors.py`)**
   Computes 70 features, combining 55 3D Patterson descriptors (unit-cell/ASU spike-winsorized moments, spherical radial-shell profiles across 60 Å, intermolecular-to-intramolecular ratios, 3D EDT void/flat-channel radii, and 3D ridge skeleton branch density) with 15 standard pre-phasing diffraction/indexing features (native_d_min, d_max, Wilson B-factor, low-res Babinet intensity ratio, sorted cell lengths, asu_equiv_radius, space group), and benchmarks Random Forest, `HistGradientBoostingRegressor` (L2 & robust L1), and LightGBM (if installed):
   ```bash
   python generate_descriptors.py --input sf_files.txt --output additional_descriptors.txt --workers 8
   python train_descriptors.py training_data.txt validation_data.txt --descriptors additional_descriptors.txt --map-metadata map_metadata.tsv --test-file test_data.txt --output-model descriptor_model.joblib
   ```

4. **Train Multi-Modal 3D Deep Models, Export & Run Unified Inference (`train.py`, `export_to_onnx.py`, `predict_solvent_content.py`)**
   Trains `ResidualUNetSE3D` (`unet`) or `ViTVNet` (`vitvnet`) with 48-way 3D cube-symmetry augmentations, pre-phasing metadata FiLM fusion (`--map-metadata`), Weighted Huber loss with Inverse Label-Density Weighting, CUDA mixed precision (`torch.amp`), and `AdamW` + cosine warmup (supporting multi-GPU `torchrun` DDP):
   ```bash
   python train.py training_data.txt validation_data.txt slicesolv --map-metadata slice_metadata.tsv --batch-size 64 --family-weights dataset_build/manifest.tsv
   python train.py training_data.txt validation_data.txt unet --map-metadata map_metadata.tsv
   python train.py training_data.txt validation_data.txt vitvnet --map-metadata map_metadata.tsv
   python predict_solvent_content.py example.mtz models/best_slicesolv.pt --gpu
   python predict_solvent_content.py example.map descriptor_model.joblib
   python export_to_onnx.py models/best_slicesolv.pt slicesolv --output slicesolv_model.onnx
   ```

## Running Tests

```bash
python -m unittest discover -s tests -v
```
