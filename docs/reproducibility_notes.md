# Reproducibility Notes

The study evaluates how LIDC-IDRI pulmonary nodule malignancy metrics change
under label definitions, reader-count filters, ambiguity handling, protocol
definitions, and threshold policies.

To reproduce the workflow, users need:

- A local LIDC-IDRI download from TCIA.
- The preprocessing and manifest configuration used for the target analysis.
- Patient-level split definitions.
- A compatible Python and PyTorch environment.
- A fixed random seed for training and evaluation.

Prediction-level outputs, split definitions, and analysis products should be
stored outside the repository, for example under a local `outputs/` directory
that is ignored by Git.
